"""Preregister and evaluate paired whole-step AVBD experiments. Standard library only."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics as stats
import sys
from pathlib import Path


SOFT = ("five", "cloth", "dense")
RIGID = ("stack4096", "chain396", "pressure1548")
JOINT = ("jointMixed1024", "jointAxial1024")
PAIR_VALUES = ("anchorGap", "centerSpeed", "angularMomentumPerMass", "energyGrowth")
PAIR_MAXIMA = dict(zip(PAIR_VALUES, (0.001, 0.001, 0.002, 0.005)))
PAIR_CHECKS = ("pointFreedom", "lockedAxes", "acceptedLoad", "breakRelease", "rejectRetry")
PHYSICS = {
    **{case: PAIR_VALUES + PAIR_CHECKS for case in JOINT},
    "five": ("penetration", "firstRebound", "loadedTip", "skinStretch", "finalStrain", "mixedReaction"),
    "cloth": ("drape", "support", "strain"),
    "dense": ("fourSheets", "support", "strain"),
    "stack4096": ("support", "penetration", "lateSpeed", "contactEdit", "sleepWake"),
    "chain396": ("transfer", "slip", "formation"),
    "pressure1548": ("transfer", "penetration", "slip", "formation"),
    "sparse": ("unloadRebound", "sleepWake"),
}
OBSERVABLES = {
    **{case: PAIR_VALUES for case in JOINT},
    "five": ("penetration", "firstRebound", "loadedTip", "skinStretch", "finalStrain"),
    "cloth": ("strain",),
    "dense": ("strain",),
    "stack4096": ("penetration", "lateSpeed"),
    "chain396": ("transfer", "slip"),
    "pressure1548": ("transfer", "penetration", "slip"),
    "sparse": ("unloadRebound",),
}
COMMON = ("physics", "boundedWork", "singlePublication", "actualBackend", "workCoverage")
DEFAULT_ITERATIONS = 4
OUTCOMES = ("fullP95Ms", "windowP95Ms", "cpuMs")
SPEEDUPS = ("fullScaling", "windowScaling")
AXES = {
    "assembly": ("npToRowsMs", "ms/frame"),
    "movement": ("copiedBytes", "bytes/frame"),
    "colorBuild": ("colorBuildMs", "ms/frame"),
    "colorSchedule": ("barriers", "barriers/frame"),
    "colorWidth": ("narrowFrontierWorkPct", "% of work"),
    "locality": ("llcMissesPerRow", "misses/row"),
    "workerTail": ("lastTileToJoinUs", "us/frame"),
    "workerMerge": ("mergeCpuUs", "thread-us/frame"),
    "workerIdle": ("readyIdleWorkerMs", "worker-ms/frame"),
}
DEVICE = {
    "upload": ("h2dBytes", "bytes/frame"),
    "readback": ("d2hBytes", "bytes/frame"),
    "deviceWork": ("deviceEventMs", "ms/frame"),
    "hostWait": ("streamWaitMs", "ms/frame"),
    "deviceLocality": ("sectorsPerRequest", "sectors/request"),
    "submissions": ("launches", "launches/frame"),
}

DEVELOPMENT_STAGES = ("safety", "coverage", "quality")


def development_decision(stage, observations):
    """Evaluate only the requested development scope. Never authorizes promotion."""
    require(stage in DEVELOPMENT_STAGES and observations, "missing development stage or observations")
    issues = []
    for sample in observations:
        for level in DEVELOPMENT_STAGES:
            checks = sample.get(level) or {"evidence": None}
            for key, value in checks.items():
                if value is True:
                    continue
                require(value is None or value is False, "checks must be boolean or unknown")
                issues.append(dict(source=sample["source"], stage=level, check=key,
                                   status="HOLD" if value is None else "FAIL",
                                   blocking=DEVELOPMENT_STAGES.index(level) <= DEVELOPMENT_STAGES.index(stage)))
    blockers = {issue["status"] for issue in issues if issue["blocking"]}
    status = "FAIL" if "FAIL" in blockers else "HOLD" if blockers else "PASS"
    return dict(stage=stage, status=status, issues=issues, releaseEligible=False)


def budget_decision(stage, samples):
    """Group complete development trials by workload. Never mix workers or arms across budgets."""
    require(stage in DEVELOPMENT_STAGES and samples, "missing budget trials")
    rows = {}
    for (case, budget), observations in samples.items():
        require(type(budget) is int and 1 <= budget <= 128, "invalid iteration request")
        rows.setdefault(case, {})[budget] = {
            level: development_decision(level, observations)["status"] for level in DEVELOPMENT_STAGES}
    results = {}
    for case, trials in rows.items():
        ordered = sorted(trials)
        first = {level: next((n for n in ordered if trials[n][level] == "PASS"), None)
                 for level in ("coverage", "quality")}
        regressions = [n for n in ordered if first["quality"] and n > first["quality"]
                       and trials[n]["quality"] == "FAIL"]
        # A crash at a lower (or higher) budget cannot be hidden by another trial.
        unsafe = [trials[n]["safety"] for n in ordered if trials[n]["safety"] != "PASS"]
        states = [trials[n][stage] for n in ordered]
        status = (("FAIL" if "FAIL" in unsafe else "HOLD") if unsafe else
                  "PASS" if "PASS" in states else "HOLD" if "HOLD" in states else "FAIL")
        results[case] = dict(status=status, trials=trials, firstPassingRequest=first,
                             observationCounts={n: len(samples[case, n]) for n in ordered},
                             qualityLossAtHigherRequests=regressions, sweetSpot=trials.get(DEFAULT_ITERATIONS))
    statuses = {r["status"] for r in results.values()}
    return dict(stage=stage, status="FAIL" if "FAIL" in statuses else "HOLD" if "HOLD" in statuses else "PASS",
                workloads=results, releaseEligible=False)


def probe_rows(lines, tag):
    rows = []
    for line in lines:
        if line.startswith(f"[{tag}] "):
            pairs = [token.split("=", 1) for token in line.split()[1:] if "=" in token]
            row = dict(pairs)
            require(len(row) == len(pairs), "duplicate field in " + tag)
            rows.append(row)
    return rows


def device_healthy(lines):
    return not any(re.search(r"internal CUDA error|CUDA_ERROR_|Error code [1-9]\d*!", line, re.I)
                   for line in lines)


def measurements(values):
    # Preserve the failed finite check and the source log in standards-compliant JSON.
    return {k: v if math.isfinite(v) else None for k, v in values.items()}


def scissor_observations(lines, source):
    """Read one strict, two-interface RC run. Old probes omitted Direct loop/cargo evidence."""
    cases, totals = probe_rows(lines, "GPU_ARTI"), probe_rows(lines, "GPU_ARTI_SUMMARY")
    require(len(cases) == 2 and len(totals) == 1 and totals[0].get("total") == "2" and
            {r.get("direct") for r in cases} == {"0", "1"} and
            {r.get("case") for r in cases} == {"arti_scissor_lift"} and
            len({r["frames"] for r in cases}) == 1 and int(cases[0]["frames"]) in (120, 600),
            "expected a complete --case arti_scissor_lift or arti_scissor_long log")
    require(all(r["pass"] in ("0", "1") for r in cases) and
            int(totals[0]["passed"]) == sum(int(r["pass"]) for r in cases), "inconsistent RC summary")
    require(len({r.get("requestedIterations") for r in cases}) == 1, "RC budgets differ across interfaces")
    requested = cases[0].get("requestedIterations")
    require(requested is None or 1 <= int(requested) <= 128, "invalid RC request")
    observations = []
    for r in cases:
        metrics = {k: float(r[k]) for k in ("maxTopY", "maxBaseY", "baseTiltDeg", "topTiltDeg",
                                             "loopErr", "minCargoY")}
        metrics.update((k, float(r[k])) for k in ("minCargoLocalY", "lowFrame", "maxCargoLocalX") if k in r)
        # A dropped box can remain above the world-height cutoff while the lift rises past it.
        cargo = metrics["minCargoY"] > 3.8
        if "minCargoLocalY" in metrics:
            cargo = cargo and metrics["minCargoLocalY"] > 0.0
        observations.append(dict(source=f"{source}/direct={r['direct']}", frames=int(r["frames"]),
                                 workload="lift" + r["frames"], requestedIterations=int(requested) if requested else None,
                                 safety=dict(valid=r.get("safe") == "1", deviceHealthy=device_healthy(lines),
                                             finite=all(map(math.isfinite, metrics.values()))),
                                 coverage=dict(lift=r.get("covered") == "1", complete=r.get("completed") == r["frames"],
                                               cargo=cargo),
                                 quality=dict(physicalContract=r["pass"] == "1"), measurements=measurements(metrics)))
    return observations


def support_observations(lines, source):
    """Keep impact depth, settled support and captured graph work separate."""
    request, = probe_rows(lines, "VOLUME_REQUEST")
    window, = probe_rows(lines, "SUPPORT_WINDOW")
    support, = probe_rows(lines, "STATIC_SUPPORT")
    run, = probe_rows(lines, "GPU_VOLUME")
    requested = int(request["position"])
    require(request["scope"] == "support" and request["velocity"] == "1" and 1 <= requested <= 128
            and run["status"] in ("PASS", "FAIL"), "invalid volume support log")
    graphs = probe_rows(lines, "AVBD_UNIFIED_GRAPH")
    captured = sorted({int(g["outerIters"]) for g in graphs})
    graph_ok = (captured == [max(4, min(16, requested))] and all(g["volVerts"] == run["nodes"] for g in graphs)
                if graphs else None)
    metrics = {k: float(support[k]) for k in ("gapMin", "supportRatio", "tailSpeed", "unload", "energyRatio", "minJ")}
    metrics["tailMinGap"] = float(window["tailMinGap"])
    case = f"{run['mode']}/{run['nodes']}/{run['collisionNodes']}/{window['targetFrames']}"
    return [dict(source=source, workload=case, workers=int(run["workers"]), frames=int(run["frames"]),
                 requestedIterations=requested, capturedOuterIterations=captured, measurements=measurements(metrics),
                 safety=dict(valid=window["safe"] == "1" and run["invalid"] == "0", deviceHealthy=device_healthy(lines),
                             graphBudget=graph_ok, finite=all(map(math.isfinite, metrics.values()))),
                 coverage=dict(complete=run["frames"] == window["targetFrames"], settled=window["settled"] == "1"),
                 quality=dict(physicalContract=run["status"] == "PASS"))]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def number(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def cases(scope, backend):
    # This workload is for isolated joint groups. Shared solver changes still
    # require the existing affected suites. Kernel events cannot qualify an SDK step.
    if scope == "joint":
        return JOINT
    base = {"soft": SOFT, "rigid": RIGID, "shared": SOFT + RIGID}[scope]
    return base + (("sparse",) if backend == "cuda" else ())


def axes(backend):
    return {**AXES, **(DEVICE if backend == "cuda" else {})}


def workers(case, plan=None):
    defaults = (1, 4, 8) if case in RIGID + JOINT else (4, 8)
    return tuple(plan["workerCounts"][case]) if plan is not None and "workerCounts" in plan else defaults


def iterations(case, plan):
    return DEFAULT_ITERATIONS if plan["version"] == 1 else plan["iterationBudgets"][case]


def template(scope, backend):
    suite = cases(scope, backend)
    return dict(
        version=2,
        iterationBudgets=dict.fromkeys(suite, DEFAULT_ITERATIONS),
        scope=scope,
        backend=backend,
        hypothesis="",
        environment="",
        rounds=6,
        profileRounds=3,
        uncertaintyPct=3,
        maxLoadDifferencePP=5,
        primary={"case": suite[0], "metric": "windowP95Ms", "minGainPct": 0},
        workloads={c: "" for c in suite},
        binaries={"production": [], "candidate": [], "anchor": ""},
        qualityLimits={c: {k: {"min": None, "max": None} for k in OBSERVABLES[c]} for c in suite},
        axes={
            a: dict(metric=m, unit=u, basis="direct", definition="", maxRisePct=5, maxRiseAbsolute=0)
            for a, (m, u) in axes(backend).items()
        },
    )


def validate_plan(p):
    suite = cases(p["scope"], p["backend"])
    require(type(p["version"]) is int and p["version"] in (1, 2) and p["backend"] in ("cpu", "cuda"),
            "unsupported plan version/backend")
    if p["version"] == 1:
        require("iterationBudgets" not in p, "version 1 fixes all comparisons at four sweeps")
    else:
        budgets = p.get("iterationBudgets")
        require(isinstance(budgets, dict) and set(budgets) == set(suite)
                and all(type(n) is int and 1 <= n <= 128 for n in budgets.values()),
                "register a bounded integer iteration budget for every workload")
    require(type(p["rounds"]) is int and p["rounds"] >= 6, "at least six interleaved rounds")
    require(type(p["profileRounds"]) is int and p["profileRounds"] >= 3, "at least three paired profiles")
    if "workerCounts" in p:
        counts = p["workerCounts"]
        require(isinstance(counts, dict) and set(counts) == set(suite), "register worker counts for every workload")
        for case, values in counts.items():
            require(isinstance(values, list) and values and all(type(v) is int for v in values)
                    and values == sorted(set(values)) and set(values) <= {1, 4, 8}
                    and set(workers(case)) <= set(values), "invalid or weakened worker counts for " + case)
    for key, cap in (("uncertaintyPct", 3), ("maxLoadDifferencePP", 5)):
        require(number(p[key]) and p[key] <= cap, key)
    require(
        all(isinstance(p[k], str) and p[k].strip() for k in ("hypothesis", "environment")),
        "describe hypothesis and machine/configuration",
    )
    require(
        set(p["workloads"]) == set(suite) and all(v.strip() for v in p["workloads"].values()),
        "register each workload, frame window, quality runner and runtime arguments",
    )
    require(set(p["qualityLimits"]) == set(suite), "register physical limits per case")
    for case, limits in p["qualityLimits"].items():
        require(set(limits) == set(OBSERVABLES[case]), "incomplete physical limits for " + case)
        for name, bounds in limits.items():
            low, high = bounds["min"], bounds["max"]
            require(
                any(v is not None for v in (low, high))
                and all(v is None or (type(v) in (float, int) and math.isfinite(v)) for v in (low, high))
                and (low is None or high is None or low <= high),
                "register physical bound for " + name,
            )
            if case in JOINT:
                require(number(high) and high <= PAIR_MAXIMA[name], "relaxed joint limit for " + name)
    primary = p["primary"]
    require(
        primary["case"] in suite
        and primary["metric"] in OUTCOMES + SPEEDUPS
        and number(primary["minGainPct"])
        and primary["minGainPct"] < 100,
        "invalid primary outcome",
    )
    require(set(p["axes"]) == set(axes(p["backend"])), "incomplete pipeline dimensions")
    names = set()
    for key, v in p["axes"].items():
        require(
            v["metric"] not in names
            and v["metric"].strip()
            and v["unit"].strip()
            and v["definition"].strip(),
            "define a distinct counter, unit, collection boundaries and trade-off for " + key,
        )
        require(
            v["basis"] in ("direct", "proxy") and number(v["maxRisePct"]) and number(v["maxRiseAbsolute"]),
            key,
        )
        names.add(v["metric"])


def runtime_identity(files):
    from avbd_benchmark_host import runtime_binaries

    paths = []
    for f in files:
        if f.is_dir():
            paths.extend(runtime_binaries(f, ("SnippetDeformableSurfaceAVBD", "SnippetDeformableVolumeAVBD")))
        else:
            paths.append(f)
    require(paths, "empty runtime identity")
    ids = {f.name: digest(f) for f in paths}
    require(len(ids) == len(paths), "duplicate runtime filename")
    return ids


def diagnostic_identity(path, origin):
    """Bind actual diagnostic files and reviewed provenance; never grant physics qualification."""
    doc = read(path)
    require(doc.get("kind") == "avbd-diagnostic-companion-v1", "invalid diagnostic manifest")
    require(doc.get("originIdentities") == origin, "diagnostic origin does not match timing binaries")
    require(isinstance(doc.get("binaries"), list) and doc["binaries"], "missing actual diagnostic binaries")
    ids = runtime_identity([(path.parent / name).resolve() for name in doc["binaries"]])
    require(ids.keys() == origin.keys(), "diagnostic runtime file sets differ")
    changed = {name for name in ids if ids[name] != origin[name]}
    declared = doc.get("instrumentedFiles")
    require(isinstance(declared, list) and len(declared) == len(set(declared))
            and set(declared) == changed and changed, "unregistered diagnostic binary changes")
    review = doc.get("review", {})
    require(all(isinstance(review.get(k), str) and review[k].strip() for k in ("reviewer", "scope", "limitations")),
            "describe diagnostic source review and measurement limitations")
    for field in ("sourceArtifacts", "reviewedDiffs", "validationArtifacts"):
        artifacts = doc.get(field)
        require(isinstance(artifacts, dict) and artifacts, "missing diagnostic " + field)
        for name, sha in artifacts.items():
            require(isinstance(name, str) and name and isinstance(sha, str)
                    and digest((path.parent / name).resolve()) == sha, "diagnostic artifact changed: " + str(name))
            if field == "validationArtifacts":
                validation = read((path.parent / name).resolve())
                require(isinstance(validation, dict) and validation.get("status") == "PASS",
                        "diagnostic validation did not pass: " + name)
    return dict(manifest=str(path.resolve()), sha256=digest(path), identities=ids, originIdentities=origin)


def validate_diagnostics(p):
    bindings = p.get("diagnostics", {})
    require(isinstance(bindings, dict) and set(bindings) <= set(p["identities"]), "invalid diagnostic arms")
    for arm, binding in bindings.items():
        require(isinstance(binding, dict) and isinstance(binding.get("manifest"), str), "unlocked diagnostic binding")
        require(diagnostic_identity(Path(binding["manifest"]), p["identities"][arm]) == binding,
                "diagnostic binding changed after lock")


def evidence_identity(p, doc, ref):
    actual = {arm: p["identities"][arm] for arm in (ref, "candidate")}
    companions = doc.get("diagnostics")
    if companions is None:
        require("originIdentities" not in doc, "diagnostic origin without a registered companion")
        require(doc["identities"] == actual, "unmatched binaries")
        return
    require(isinstance(companions, dict) and companions and set(companions) <= set(actual), "invalid evidence companions")
    require(doc.get("originIdentities") == actual, "unmatched diagnostic origins")
    require(all(r.get("phase") == "profile" for r in doc["records"]), "diagnostic companion may supply profile only")
    for arm, sha in companions.items():
        binding = p.get("diagnostics", {}).get(arm)
        require(binding is not None and sha == binding["sha256"], "unregistered diagnostic companion")
        actual[arm] = binding["identities"]
    require(doc["identities"] == actual, "unmatched actual diagnostic binaries")


def freeze(path, out):
    p = read(path)
    validate_plan(p)
    files = p.pop("binaries")
    require(set(files) == {"production", "candidate", "anchor"}, "need current and anchored comparisons")
    require(isinstance(files["anchor"], str) and files["anchor"].strip(), "specify the fixed anchor manifest")
    anchor_path = path.parent / files["anchor"]
    anchor = read(anchor_path)
    require(anchor["kind"] == "avbd-pipeline-anchor-v1", "invalid anchor manifest")
    ids = {"anchor": anchor["identities"]}
    p["anchorSha256"] = digest(anchor_path)
    for arm in ("production", "candidate"):
        require(isinstance(files[arm], list) and files[arm], "supply actual runtime files for " + arm)
        ids[arm] = runtime_identity([(path.parent / name).resolve() for name in files[arm]])
    require(
        ids["production"].keys() == ids["candidate"].keys() == ids["anchor"].keys(),
        "runtime file sets differ",
    )
    require(
        ids["candidate"] != ids["production"], "identical A/A is a noise control, not a release candidate"
    )
    p["identities"] = ids
    if "diagnostics" in p:
        manifests = p["diagnostics"]
        require(isinstance(manifests, dict) and set(manifests) <= set(ids), "invalid diagnostic arms")
        require(all(isinstance(name, str) and name.strip() for name in manifests.values()), "supply diagnostic manifest paths")
        p["diagnostics"] = {arm: diagnostic_identity((path.parent / name).resolve(), ids[arm])
                            for arm, name in manifests.items()}
    save(out, p)
    print("Plan SHA-256", digest(out))


def interval(values):
    # Each value already pairs both binaries (and both worker counts for scaling).
    center = stats.mean(values)
    rng = random.Random(20261130)
    if min(values) == max(values):
        return center, center, center
    estimates = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(2000))
    return center, estimates[49], estimates[1949]


def worker_pair_summary(pairs, load_limit):
    """Describe one binary at two worker counts, paired by round in acquisition order."""
    if any(
        r is None or type(r.get("order")) is not int
        or not number(r.get("otherBusyPct")) or r["otherBusyPct"] > 100
        or any(not number(r.get(k)) or r[k] <= 0 for k in OUTCOMES)
        for pair in pairs for r in pair
    ):
        return {"comparable": False, "reason": "incomplete worker timings"}

    def ratios(metric, numerator, denominator):
        logs = [math.log(pair[numerator][metric] / pair[denominator][metric]) for pair in pairs]
        return [math.exp(x) for x in interval(logs)]

    gaps = [b["otherBusyPct"] - a["otherBusyPct"] for a, b in pairs]
    imbalance = max(abs(stats.mean(gaps)), stats.median(map(abs, gaps)))
    orders = [(a["order"], b["order"]) for a, b in pairs]
    balanced = (
        abs(2 * sum(a < b for a, b in orders) - len(orders)) <= 1
        and all(a != b for a, b in orders)
        and all(max(a) < min(b) for a, b in zip(orders, orders[1:]))
    )
    return dict(
        ms=[stats.geometric_mean(pair[i]["windowP95Ms"] for pair in pairs) for i in (0, 1)],
        cpu=[stats.geometric_mean(pair[i]["cpuMs"] for pair in pairs) for i in (0, 1)],
        speed=ratios("windowP95Ms", 0, 1), fullSpeed=ratios("fullP95Ms", 0, 1),
        cpuRatio=ratios("cpuMs", 1, 0), backgroundPP=imbalance, balancedOrder=balanced,
        comparable=balanced and imbalance <= load_limit,
        physics=all(r.get("passed") is True for pair in pairs for r in pair),
    )


def workers_interleaved(low, high, rounds):
    ordered = [
        [arm[i]["order"] for runs in (low, high) for arm in runs]
        for i in range(rounds)
    ]
    require(
        all(len(set(g)) == 4 for g in ordered)
        and all(max(a) < min(b) for a, b in zip(ordered, ordered[1:])),
        "rounds overlap or duplicate acquisition order",
    )
    low_first = [max(g[:2]) < min(g[2:]) for g in ordered]
    return (
        all(f or max(g[2:]) < min(g[:2]) for f, g in zip(low_first, ordered))
        and abs(2 * sum(low_first) - rounds) <= 1
    )


def export_soft(out, result, plan, reference):
    """Export only facts the dense headless runner actually checks or measures."""
    require(result.get("stage") == "release" and result.get("complete") is True,
            "only a complete release acquisition can be exported")
    artifacts = {"summary.json": digest(out / "summary.json")}
    records = []
    named = {axis["metric"] for axis in plan["axes"].values()}
    counters = named.intersection(
        {
            "colorMs",
            "primalWaves",
            "compileMs",
            "warmMs",
            "packSpanMs",
            "topologyBytes",
            "warmCheckSpanMs",
            "primalSpanMs",
            "rowPreparationMs",
            "contactAndNativePreparationMs",
            "contactPackMs",
            "packMs",
        }
    )
    for phase, rows in (("timing", result["runs"]), ("profile", result["profiles"])):
        for order, row in enumerate(rows):
            case, workers, rep = row["case"], row["workers"], row["rep"]
            arm = row["arm"]
            folder = Path(arm) if arm == "candidate" else Path()
            if phase == "profile" and rep:
                folder /= f"profile-{rep}"
            stem = f"{case}-{workers}-" + ("profile" if phase == "profile" else str(rep))
            log = (folder / (stem + ".log")).as_posix()
            artifacts[log] = digest(out / log)
            base = dict(case=case, workers=workers, round=rep, arm=reference if arm == "production" else arm)
            if plan["version"] == 2:
                base["iterations"] = row.get("iterations")
            if phase == "timing":
                csv = (folder / (stem + ".csv")).as_posix()
                artifacts[csv] = digest(out / csv)
                records.append(
                    dict(
                        base,
                        phase=phase,
                        source=csv,
                        order=order,
                        passed=row["gate"]["status"] == "PASS",
                        fullP95Ms=row["fullP95Ms"],
                        windowP95Ms=row["windowP95Ms"],
                        cpuMs=row["cpuProcessMsPerFrame"],
                        otherBusyPct=row["otherBusyPct"],
                        values=row.get("physicalValues", {}),
                    )
                )
            else:
                metrics = {name: row[name] for name in counters if name in row and row[name] is not None}
                if metrics:
                    records.append(dict(base, phase=phase, source=log, metrics=metrics))
                if rep == 0:
                    checks = dict(physics=row["gate"]["status"] == "PASS")
                    for key in ("singlePublication", "boundedWork"):
                        if key in row:
                            checks[key] = row[key]
                    if plan["version"] == 1 and "actualIterations" in row:
                        checks["fourSweeps"] = row["actualIterations"] == DEFAULT_ITERATIONS
                    if plan["version"] == 2:
                        base["actualIterations"] = row.get("actualIterations")
                    if case == "dense":
                        replicas = row.get("observation", {}).get("coverage", {}).get("replicas")
                        if replicas is not None:
                            checks["fourSheets"] = replicas
                    records.append(dict(base, phase="quality", source=log, checks=checks))
    # Other runners in a shared campaign can have additional preregistered binaries.
    # summary.json retains the exact subset this collector verified at entry and exit.
    ids = {arm: plan["identities"][arm] for arm in (reference, "candidate")}
    save(
        out / "evidence.json",
        dict(
            reference=reference,
            environment=plan["environment"],
            planSha256=result["planSha256"],
            identities=ids,
            artifacts=artifacts,
            records=records,
        ),
    )


def run_gate(plan_path, inputs):
    p = read(plan_path)
    validate_plan(p)
    validate_diagnostics(p)
    lock = digest(plan_path)
    suite = cases(p["scope"], p["backend"])
    refs = ["production"] + (["anchor"] if p["identities"]["anchor"] != p["identities"]["production"] else [])
    checks, measurements, worker_scaling = [], [], []

    def note(status, where, reason):
        checks.append(dict(status=status, at=where, reason=reason))

    data = {}
    for path in inputs:
        doc = read(path)
        ref = doc["reference"]
        require(
            ref in refs and doc["planSha256"] == lock and doc["environment"] == p["environment"],
            "plan/environment/reference mismatch",
        )
        evidence_identity(p, doc, ref)
        artifacts = doc["artifacts"]
        for name, sha in artifacts.items():
            require(digest(path.parent / name) == sha, "raw artifact changed: " + name)
        for r in doc["records"]:
            phase, case, arm, w, rep = (r[k] for k in ("phase", "case", "arm", "workers", "round"))
            require(
                phase in ("timing", "profile", "quality")
                and case in suite
                and arm in (ref, "candidate")
                and type(w) is int
                and w in workers(case, p)
                and type(rep) is int
                and rep >= 0,
                "invalid record key",
            )
            require(r["source"] in artifacts, "missing raw evidence: " + str(r["source"]))
            k = (ref, case, phase, arm, w, rep)
            if p["version"] == 2 and r.get("iterations") is None:
                note("HOLD", str(k), "missing iterations")
            for field in ("iterations", "actualIterations"):
                value = r.get(field)
                if value is not None and (type(value) is not int or value != iterations(case, p)):
                    note("FAIL", str(k), "iteration budget mismatch: " + field)
            require(
                rep < {"timing": p["rounds"], "profile": p["profileRounds"], "quality": 1}[phase],
                "unexpected or unpaired round",
            )
            if k in data:
                require(phase != "timing", "duplicate timing observation: " + str(k))
                field = "metrics" if phase == "profile" else "checks"
                require(not (data[k][field].keys() & r[field].keys()), "duplicate evidence for " + str(k))
                data[k][field].update(r[field])
                if phase == "quality" and r.get("actualIterations") is not None:
                    data[k]["actualIterations"] = r["actualIterations"]
            else:
                data[k] = r

    def compare(label, deltas, limit, *, percent=False, scaling=False, primary=False):
        avg, lo, hi = interval(deltas)
        if percent:
            avg, lo, hi = (100 * math.expm1(v) for v in (avg, lo, hi))
        # All deltas are oriented so that a positive cost or scaling loss is worse.
        status = "PASS"
        if lo > limit + 1e-12 or (scaling and lo > 1e-12):
            status = "FAIL"
        elif hi > limit + 1e-12 or (primary and hi >= limit - 1e-12):
            status = "HOLD"
        measurements.append(dict(at=label, delta=avg, ci95=[lo, hi], limit=limit, status=status))
        if status != "PASS":
            note(
                status, label, "regression" if status == "FAIL" else "insufficient precision or primary gain"
            )

    for ref in refs:
        arms = (ref, "candidate")
        for case in suite:
            prefix = ref + "/" + case
            time = {}
            for w in workers(case, p):
                at = prefix + "/" + str(w)
                quality = COMMON + tuple(k for k in PHYSICS[case] if k not in OBSERVABLES[case])
                if p["version"] == 1:
                    quality += ("fourSweeps",)
                if p["backend"] == "cuda":
                    quality += ("deviceExecuted",)
                    if case in JOINT:
                        quality += ("sdkStep", "deviceJointHistory", "deviceWriteback")
                for arm in arms:
                    evidence = data.get((ref, case, "quality", arm, w, 0), {})
                    if p["version"] == 2 and evidence.get("actualIterations") is None:
                        note("HOLD", at + "/" + arm, "missing actualIterations")
                    record = evidence.get("checks", {})
                    for name in quality:
                        if record.get(name) is not True:
                            note("FAIL" if record.get(name) is False else "HOLD", at + "/" + arm, name)
                for axis, contract in p["axes"].items():
                    raw = [
                        [
                            data.get((ref, case, "profile", a, w, i), {})
                            .get("metrics", {})
                            .get(contract["metric"])
                            for i in range(p["profileRounds"])
                        ]
                        for a in arms
                    ]
                    if not all(number(v) for row in raw for v in row):
                        note("HOLD", at + "/" + axis, "missing paired diagnostic observations")
                        continue
                    # Absolute units allow zero baselines, e.g. newly introduced H2D copies.
                    excess = [b - a * (1 + contract["maxRisePct"] / 100) for a, b in zip(*raw)]
                    compare(at + "/" + axis, excess, contract["maxRiseAbsolute"])
                    measurements[-1].update(
                        control=stats.mean(raw[0]),
                        candidate=stats.mean(raw[1]),
                        metric=contract["metric"],
                        unit=contract["unit"],
                        basis=contract["basis"],
                    )
                runs = [[data.get((ref, case, "timing", a, w, i)) for i in range(p["rounds"])] for a in arms]
                usable = True
                for row in runs:
                    for r in row:
                        if r is None:
                            usable = False
                            continue
                        if r.get("passed") is not True:
                            note(
                                "FAIL" if r.get("passed") is False else "HOLD",
                                at,
                                "headless run failed or incomplete",
                            )
                        if (
                            type(r.get("order")) is not int
                            or not number(r.get("otherBusyPct"))
                            or r["otherBusyPct"] > 100
                            or not all(number(r.get(key)) and r[key] > 0 for key in OUTCOMES)
                        ):
                            usable = False
                        for name, bounds in p["qualityLimits"][case].items():
                            v = r.get("values", {}).get(name)
                            location = f"{at}/{r['arm']}/{r['round']}/{name}"
                            if type(v) not in (int, float) or not math.isfinite(v):
                                note("HOLD", location, "missing finite physical measurement")
                            elif (bounds["min"] is not None and v < bounds["min"]) or (
                                bounds["max"] is not None and v > bounds["max"]
                            ):
                                note(
                                    "FAIL",
                                    location,
                                    f"observed {v} outside registered physical limits {bounds}",
                                )
                if not usable:
                    note("HOLD", at, "incomplete timing, CPU, order or background samples")
                    continue
                require(all(a["order"] != b["order"] for a, b in zip(*runs)), "duplicate acquisition order")
                orders = [a["order"] < b["order"] for a, b in zip(*runs)]
                if abs(2 * sum(orders) - len(orders)) > 1:
                    note("HOLD", at, "unbalanced A/B order")
                gaps = [b["otherBusyPct"] - a["otherBusyPct"] for a, b in zip(*runs)]
                imbalance = max(abs(stats.mean(gaps)), stats.median(map(abs, gaps)))
                if imbalance > p["maxLoadDifferencePP"]:
                    note("HOLD", at, f"background CPU differs by {imbalance:.2f} percentage points")
                    continue
                time[w] = runs
                for key in OUTCOMES:
                    deltas = [math.log(b[key] / a[key]) for a, b in zip(*runs)]
                    primary = (
                        ref == "production"
                        and case == p["primary"]["case"]
                        and key == p["primary"]["metric"]
                        and w == 8
                    )
                    compare(
                        at + "/" + key,
                        deltas,
                        -p["primary"]["minGainPct"] if primary else p["uncertaintyPct"],
                        percent=True,
                        primary=primary,
                    )
                    measurements[-1].update(
                        control=stats.geometric_mean(r[key] for r in runs[0]),
                        candidate=stats.geometric_mean(r[key] for r in runs[1]),
                    )
            if 1 in workers(case, p):
                for arm in arms:
                    pairs = [
                        tuple(data.get((ref, case, "timing", arm, w, i)) for w in (1, 4))
                        for i in range(p["rounds"])
                    ]
                    worker_scaling.append(dict(
                        reference=ref, case=case, arm=arm, workers=[1, 4],
                        **worker_pair_summary(pairs, p["maxLoadDifferencePP"]),
                    ))
                    if case in JOINT and not worker_scaling[-1]["comparable"]:
                        note("HOLD", prefix + "/" + arm, "unpaired 1 to 4 worker measurements")
            if case in JOINT and 1 in time and 4 in time:
                if not workers_interleaved(time[1], time[4], p["rounds"]):
                    note("HOLD", prefix + "/1to4", "worker counts were not interleaved in balanced pairs")
                for name, key in zip(SPEEDUPS, OUTCOMES[:2]):
                    speeds = [[a[key] / b[key] for a, b in zip(time[1][i], time[4][i])] for i in range(2)]
                    compare(prefix + "/1to4/" + name,
                            [math.log(a / b) for a, b in zip(*speeds)], p["uncertaintyPct"],
                            percent=True, scaling=True)
                    measurements[-1].update(controlSpeedup=stats.geometric_mean(speeds[0]),
                                            candidateSpeedup=stats.geometric_mean(speeds[1]))
            if 4 not in time or 8 not in time:
                continue
            if not workers_interleaved(time[4], time[8], p["rounds"]):
                note("HOLD", prefix, "worker counts were not interleaved in balanced pairs")
            if case in JOINT:
                for i, arm in enumerate(arms):
                    pair = worker_pair_summary(list(zip(time[4][i], time[8][i])), p["maxLoadDifferencePP"])
                    worker_scaling.append(dict(reference=ref, case=case, arm=arm, workers=[4, 8], **pair))
                    if not pair["comparable"]:
                        note("HOLD", prefix + "/" + arm, "unpaired 4 to 8 worker measurements")
            for name, key in zip(SPEEDUPS, OUTCOMES[:2]):
                speeds = [[a[key] / b[key] for a, b in zip(time[4][i], time[8][i])] for i in range(2)]
                deltas = [math.log(a / b) for a, b in zip(*speeds)]
                primary = (
                    ref == "production" and case == p["primary"]["case"] and name == p["primary"]["metric"]
                )
                compare(
                    prefix + "/" + name,
                    deltas,
                    -p["primary"]["minGainPct"] if primary else p["uncertaintyPct"],
                    percent=True,
                    scaling=True,
                    primary=primary,
                )
                measurements[-1].update(
                    controlSpeedup=math.exp(stats.mean(map(math.log, speeds[0]))),
                    candidateSpeedup=math.exp(stats.mean(map(math.log, speeds[1]))),
                )
    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "HOLD" if checks else "PASS"
    return dict(status=status, planSha256=lock, issues=checks, measurements=measurements,
                workerScaling=worker_scaling, iterationBudgets={case: iterations(case, p) for case in suite})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    probes = {"rc": scissor_observations, "support": support_observations}
    for name, reader in probes.items():
        probe = sub.add_parser(name, help=reader.__doc__)
        probe.add_argument("logs", nargs="+", type=Path)
        probe.add_argument("--stage", choices=DEVELOPMENT_STAGES, default="coverage")
        probe.add_argument("--sweep", action="store_true", help="Group each workload by iteration request")
        probe.add_argument("--out", type=Path)
    anchor = sub.add_parser("anchor", help="Record the accepted baseline once for a series of experiments")
    anchor.add_argument("output", type=Path)
    anchor.add_argument("files", nargs="+", type=Path)
    init = sub.add_parser("template")
    init.add_argument("scope", choices=("soft", "rigid", "shared", "joint"))
    init.add_argument("backend", choices=("cpu", "cuda"))
    init.add_argument("output", type=Path)
    reg = sub.add_parser("lock")
    reg.add_argument("spec", type=Path)
    reg.add_argument("output", type=Path)
    check = sub.add_parser("check")
    check.add_argument("plan", type=Path)
    check.add_argument("evidence", type=Path, nargs="+")
    check.add_argument("--out", type=Path)
    args = cli.parse_args()
    try:
        if args.action in probes:
            observations = []
            device_faults = []
            for log in args.logs:
                raw = log.read_bytes()
                encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
                lines = raw.decode(encoding, errors="replace").splitlines()
                # A fatal CUDA error may abort before the summary or budget is printed.
                if not device_healthy(lines):
                    device_faults.append(dict(source=str(log), safety=dict(deviceHealthy=False)))
                    continue
                observations.extend(probes[args.action](lines, str(log)))
            if device_faults:
                observations.extend(device_faults)
                result = development_decision(args.stage, observations)
            elif args.sweep:
                samples = {}
                for row in observations:
                    key = (row["workload"], row["requestedIterations"])
                    samples.setdefault(key, []).append(row)
                result = budget_decision(args.stage, samples)
            else:
                result = development_decision(args.stage, observations)
            if args.out:
                save(args.out, dict(result, observations=observations,
                                    logs={str(log): digest(log) for log in args.logs}))
            print(json.dumps(result, ensure_ascii=False))
            return {"PASS": 0, "FAIL": 1, "HOLD": 2}[result["status"]]
        if args.action == "anchor":
            save(args.output, dict(kind="avbd-pipeline-anchor-v1", identities=runtime_identity(args.files)))
        elif args.action == "template":
            save(args.output, template(args.scope, args.backend))
        elif args.action == "lock":
            freeze(args.spec, args.output)
        else:
            result = run_gate(args.plan, args.evidence)
            if args.out:
                save(args.out, result)
            print(
                json.dumps(
                    result if not args.out else {"status": result["status"], "issues": len(result["issues"])},
                    ensure_ascii=False,
                )
            )
            return {"PASS": 0, "FAIL": 1, "HOLD": 2}[result["status"]]
    except (ValueError, KeyError, TypeError, OverflowError, OSError) as exc:
        print(f"Invalid or incomplete evidence: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
