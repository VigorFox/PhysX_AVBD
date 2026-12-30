"""Regression tests for release decisions, independent of the local SDK."""

import contextlib
import collections
import io
import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import avbd_pipeline_harness as h


class RcDevelopment(unittest.TestCase):
    def test_truncated_device_error_blocks_even_without_a_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "terminated.log"
            log.write_text("PhysX Internal CUDA error. Simulation cannot continue! Error code 700!", encoding="utf-16")
            with mock.patch.object(sys, "argv", ["harness", "rc", str(log), "--sweep"]), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(h.main(), 1)

    def test_both_interfaces_and_strict_quality(self):
        header = ("[GPU_ARTI] case=arti_scissor_lift frames=120 completed=120 safe=1 covered=1 "
                  "maxTopY=5.7 maxBaseY=0.25 baseTiltDeg=0.1 topTiltDeg=1.2 minCargoY=4.1 ")
        lines = [header + "direct=0 loopErr=0.001 pass=1", header + "direct=1 loopErr=0.007 pass=0",
                 "[GPU_ARTI_SUMMARY] passed=1 total=2"]
        observations = h.scissor_observations(lines, "rc")
        self.assertEqual(h.development_decision("coverage", observations)["status"], "PASS")
        self.assertEqual(h.development_decision("quality", observations)["status"], "FAIL")
        for old, new in [("safe=1", "safe=0"), ("loopErr=0.001", "loopErr=nan"), ("minCargoY=4.1", "minCargoY=0.25")]:
            bad = h.scissor_observations([r.replace(old, new) for r in lines], "rc")
            self.assertEqual(h.development_decision("coverage", bad)["status"], "FAIL")
        for bad in (lines[1:], lines[:-1], [r.replace("direct=1", "direct=0") for r in lines]):
            with self.assertRaises(ValueError):
                h.scissor_observations(bad, "rc")
        bad = h.scissor_observations(lines + ["PhysX Internal CUDA error. Error code 715!"], "rc")
        self.assertEqual(h.development_decision("safety", bad)["status"], "FAIL")
        nan = h.scissor_observations([r.replace("loopErr=0.001", "loopErr=nan") for r in lines], "rc")
        self.assertIsNone(nan[0]["measurements"]["loopErr"])
        with self.assertRaises(ValueError):
            h.scissor_observations([lines[0] + " requestedIterations=8", *lines[1:]], "rc")
        with self.assertRaises(ValueError):
            h.scissor_observations([lines[0] + " direct=0", *lines[1:]], "rc")

    def test_scissor_detects_cargo_below_a_rising_platform_and_reads_old_logs(self):
        header = ("[GPU_ARTI] case=arti_scissor_lift frames=600 completed=600 safe=1 covered=1 "
                  "maxTopY=6.6 maxBaseY=0.25 baseTiltDeg=0.2 topTiltDeg=5.2 minCargoY=4.1 "
                  "loopErr=0.0012 pass=1 ")
        summary = "[GPU_ARTI_SUMMARY] passed=2 total=2"
        old = [header + "direct=0", header + "direct=1"]
        extra = " minCargoLocalY=0.21 lowFrame=22 maxCargoLocalX=0.26"
        current = [line + extra for line in old]
        before = h.scissor_observations(old + [summary], "rc")
        after = h.scissor_observations(current + [summary], "rc")
        for a, b in zip(before, after):
            self.assertNotIn("minCargoLocalY", a["measurements"])
            self.assertEqual(b["measurements"], dict(a["measurements"], minCargoLocalY=0.21,
                                                       lowFrame=22, maxCargoLocalX=0.26))
            for stage in ("safety", "coverage", "quality"):
                self.assertEqual(a[stage], b[stage])
        dropped = current[1].replace("LocalY=0.21", "LocalY=-1.82")
        lost = h.scissor_observations([current[0], dropped, summary], "rc")
        self.assertEqual(h.development_decision("safety", lost)["status"], "PASS")
        self.assertEqual(h.development_decision("coverage", lost)["status"], "FAIL")
        current[1] = current[1].replace("LocalY=0.21", "LocalY=nan")
        bad = h.scissor_observations(current + [summary], "rc")
        self.assertEqual(h.development_decision("safety", bad)["status"], "FAIL")

    def test_support_distinguishes_steady_state_from_impact_and_checks_graph(self):
        lines = ["[VOLUME_REQUEST] position=8 velocity=1 scope=support",
                 "[AVBD_UNIFIED_GRAPH] outerIters=8 volVerts=1331",
                 "[SUPPORT_WINDOW] peakGap=-0.005 tailMinGap=-0.0008 safe=1 settled=1 targetFrames=180",
                 "[STATIC_SUPPORT] gapMin=-0.005 supportRatio=1 tailSpeed=0.01 unload=0 energyRatio=1 minJ=0.96",
                 "[GPU_VOLUME] mode=box workers=4 frames=180 nodes=1331 collisionNodes=1331 invalid=0 status=FAIL"]
        rows = h.support_observations(lines, "box")
        self.assertEqual(h.development_decision("coverage", rows)["status"], "PASS")
        self.assertEqual(h.development_decision("quality", rows)["status"], "FAIL")
        for old, new, expected in [("outerIters=8", "outerIters=4", "FAIL"), ("settled=1", "settled=0", "FAIL"),
                                   ("AVBD_UNIFIED_GRAPH", "UNOBSERVED", "HOLD"), ("frames=180", "frames=50", "FAIL")]:
            bad = h.support_observations([r.replace(old, new) for r in lines], "box")
            self.assertEqual(h.development_decision("coverage", bad)["status"], expected)

    def test_budget_sweep_never_combines_partial_successes_or_hides_unsafe_steps(self):
        def sample(ok, safe=True):
            return dict(source="x", safety=dict(valid=safe), coverage=dict(done=True), quality=dict(physics=ok))
        trials = {("a", 4): [sample(True), sample(False)], ("a", 8): [sample(False), sample(True)]}
        self.assertEqual(h.budget_decision("quality", trials)["status"], "FAIL")
        trials["a", 12] = [sample(True), sample(True)]
        trials["a", 16] = [sample(False), sample(True)]
        result = h.budget_decision("quality", trials)
        self.assertEqual(result["status"], "PASS")
        self.assertFalse(result["releaseEligible"])
        self.assertEqual(result["workloads"]["a"]["firstPassingRequest"]["quality"], 12)
        self.assertEqual(result["workloads"]["a"]["qualityLossAtHigherRequests"], [16])
        trials["a", 4][1] = sample(False, False)
        self.assertEqual(h.budget_decision("quality", trials)["status"], "FAIL")

    def test_unknown_evidence_holds_requested_stage(self):
        sample = dict(source="partial", safety={"finite": True})
        self.assertEqual(h.development_decision("safety", [sample])["status"], "PASS")
        self.assertEqual(h.development_decision("coverage", [sample])["status"], "HOLD")
        with self.assertRaises(ValueError):
            h.development_decision("coverage", [])


class JointGate(unittest.TestCase):
    def test_joint_requires_both_layouts_and_single_worker_control(self):
        for backend in ("cpu", "cuda"):
            p = h.template("joint", backend)
            p.update(hypothesis="fuse disjoint intervals", environment="fixture")
            self.assertEqual(set(p["workloads"]), {"jointMixed1024", "jointAxial1024"})
            for case in h.JOINT:
                self.assertEqual(h.workers(case, p), (1, 4, 8))
                p["workloads"][case] = "150 frames"
                for name in h.PAIR_VALUES:
                    p["qualityLimits"][case][name]["max"] = h.PAIR_MAXIMA[name]
            for dim in p["axes"].values():
                dim["definition"] = "measured"
            h.validate_plan(p)
            p["workerCounts"] = dict.fromkeys(h.JOINT, [4, 8])
            with self.assertRaisesRegex(ValueError, "worker counts"):
                h.validate_plan(p)
            del p["workerCounts"]
            p["qualityLimits"][h.JOINT[0]]["anchorGap"]["max"] = 0.002
            with self.assertRaisesRegex(ValueError, "relaxed joint"):
                h.validate_plan(p)


class GateFixture(unittest.TestCase):
    scope = "soft"
    backend = "cpu"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan_path = self.root / "locked.json"
        self.input = self.root / "sample.json"
        self.source = self.root / "runner.log"
        self.source.write_text("test fixture", encoding="ascii")
        for arm in ("production", "candidate"):
            folder = self.root / arm
            folder.mkdir()
            (folder / "solver.bin").write_bytes(arm.encode())
        p = h.template(self.scope, self.backend)
        suite = h.cases(self.scope, self.backend)
        p.update(environment="fixture machine", hypothesis="reduced dispatch tail")
        p["workloads"] = dict.fromkeys(suite, "fixed fixture and window")
        for dim in p["axes"].values():
            dim["definition"] = "observations over fixed frame window"
        for limits in p["qualityLimits"].values():
            for name, bounds in limits.items():
                bounds["max"] = h.PAIR_MAXIMA.get(name, 2)
        p["binaries"] = {a: [a + "/solver.bin"] for a in ("production", "candidate")}
        p["binaries"]["anchor"] = "anchor.json"
        h.save(
            self.root / "anchor.json",
            dict(
                kind="avbd-pipeline-anchor-v1",
                identities=h.runtime_identity([self.root / "production/solver.bin"]),
            ),
        )
        spec = self.root / "spec.json"
        h.save(spec, p)
        with contextlib.redirect_stdout(io.StringIO()):
            h.freeze(spec, self.plan_path)
        self.plan = h.read(self.plan_path)
        self.records = []
        for case in suite:
            counts = h.workers(case)
            for arm in ("production", "candidate"):
                for workers in counts:
                    base = dict(case=case, arm=arm, workers=workers, source=self.source.name, iterations=4)
                    self.records.append(
                        dict(
                            base,
                            phase="quality",
                            actualIterations=4,
                            round=0,
                            checks=dict.fromkeys(h.COMMON + h.PHYSICS[case], True),
                        )
                    )
                    for rep in range(3):
                        self.records.append(
                            dict(
                                base,
                                phase="profile",
                                round=rep,
                                metrics={v["metric"]: 10 for v in p["axes"].values()},
                            )
                        )
                    for rep in range(6):
                        slot = int((arm == "candidate") ^ bool(rep % 2))
                        rank = (counts[::-1] if rep % 2 else counts).index(workers)
                        cost = (8 if arm == "candidate" else 10) / workers
                        self.records.append(
                            dict(
                                base,
                                phase="timing",
                                round=rep,
                                order=2 * (len(counts) * rep + rank) + slot,
                                passed=True,
                                fullP95Ms=cost,
                                windowP95Ms=cost,
                                cpuMs=cost * workers,
                                otherBusyPct=12,
                                values=dict.fromkeys(h.OBSERVABLES[case], 0 if case in h.JOINT else 1),
                            )
                        )

    def evaluate(self, records=None):
        self.input.unlink(missing_ok=True)
        h.save(
            self.input,
            dict(
                planSha256=h.digest(self.plan_path),
                environment=self.plan["environment"],
                reference="production",
                identities={a: self.plan["identities"][a] for a in ("production", "candidate")},
                artifacts={self.source.name: h.digest(self.source)},
                records=self.records if records is None else records,
            ),
        )
        return h.run_gate(self.plan_path, [self.input])


class JointDecision(GateFixture):
    scope = "joint"

    def test_positive_and_missing_evidence(self):
        result = self.evaluate()
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(len(result["workerScaling"]), 8)
        del self.records[0]["checks"]["rejectRetry"]
        self.assertEqual(self.evaluate()["status"], "HOLD")

    def test_fast_solver_with_excess_momentum_error_fails(self):
        self.records[4]["values"]["angularMomentumPerMass"] = .00201
        self.assertEqual(self.evaluate()["status"], "FAIL")

    def test_lost_one_to_four_scaling_fails_even_when_four_to_eight_is_preserved(self):
        for r in self.records:
            if r["phase"] == "timing" and r["workers"] == 1 and r["arm"] == "candidate":
                r["windowP95Ms"] *= .9
        result = self.evaluate()
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("production/jointMixed1024/1to4/windowScaling",
                      [x["at"] for x in result["issues"]])

    def test_unpaired_single_worker_load_holds(self):
        for r in self.records:
            if r["phase"] == "timing" and r["workers"] == 1:
                r["otherBusyPct"] += 6
        self.assertEqual(self.evaluate()["status"], "HOLD")

    def test_control_must_meet_same_physics(self):
        self.records[0]["checks"]["acceptedLoad"] = False
        self.assertEqual(self.evaluate()["status"], "FAIL")


class JointCudaDecision(GateFixture):
    scope = "joint"
    backend = "cuda"

    def test_device_events_alone_cannot_qualify_sdk(self):
        for r in self.records:
            if r["phase"] == "quality":
                r["checks"]["deviceExecuted"] = True
        held = self.evaluate()
        self.assertEqual(held["status"], "HOLD")
        self.assertEqual({x["reason"] for x in held["issues"]},
                         {"sdkStep", "deviceJointHistory", "deviceWriteback"})
        for r in self.records:
            if r["phase"] == "quality":
                r["checks"].update(sdkStep=True, deviceJointHistory=True, deviceWriteback=True)
        self.assertEqual(self.evaluate()["status"], "PASS")


class PipelineGate(GateFixture):
    def test_iteration_counts_are_locked_per_case_across_both_arms(self):
        self.plan["iterationBudgets"]["five"] = 8
        self.plan_path.unlink()
        h.save(self.plan_path, self.plan)
        self.assertEqual(self.evaluate()["status"], "FAIL")
        for r in self.records:
            if r["case"] == "five":
                r["iterations"] = 8
                if r["phase"] == "quality":
                    r["actualIterations"] = 8
        self.assertEqual(self.evaluate()["status"], "PASS")
        self.records[0]["actualIterations"] = 4
        self.assertEqual(self.evaluate()["status"], "FAIL")
        del self.records[0]["actualIterations"]
        self.assertEqual(self.evaluate()["status"], "HOLD")
        self.records.append(dict(self.records[0], actualIterations=8, checks={"extra": True}))
        self.assertEqual(self.evaluate()["status"], "PASS")
        self.records[0]["actualIterations"] = 4
        self.assertEqual(self.evaluate()["status"], "FAIL")
        for invalid in (0, -1, 129, True, 4.0):
            self.plan["iterationBudgets"]["five"] = invalid
            with self.assertRaises(ValueError):
                h.validate_plan(self.plan)

    def test_legacy_plan_requires_original_four_sweep_evidence(self):
        self.plan["version"] = 1
        with self.assertRaises(ValueError):
            h.validate_plan(self.plan)
        del self.plan["iterationBudgets"]
        self.plan_path.unlink()
        h.save(self.plan_path, self.plan)
        for r in self.records:
            r.pop("iterations")
            if r["phase"] == "quality":
                del r["actualIterations"]
                r["checks"]["fourSweeps"] = True
        self.assertEqual(self.evaluate()["status"], "PASS")
        self.records[0]["actualIterations"] = 8
        self.assertEqual(self.evaluate()["status"], "FAIL")
        del self.records[0]["actualIterations"]
        self.records[0]["checks"]["fourSweeps"] = False
        self.assertEqual(self.evaluate()["status"], "FAIL")

    def test_paired_improvement(self):
        self.assertEqual(self.evaluate()["status"], "PASS")

    def test_one_to_four_reports_elapsed_speed_and_process_cpu_cost(self):
        pairs = []
        for rep in range(6):
            one = dict(order=2*rep + rep%2, windowP95Ms=12, fullP95Ms=15, cpuMs=8,
                       otherBusyPct=10, passed=True)
            four = dict(order=2*rep + 1-rep%2, windowP95Ms=6, fullP95Ms=5, cpuMs=12,
                        otherBusyPct=10, passed=True)
            pairs.append((one, four))
        result = h.worker_pair_summary(pairs, 5)
        self.assertTrue(result["comparable"])
        for metric, expected in (("speed", 2), ("fullSpeed", 3), ("cpuRatio", 1.5)):
            for value in result[metric]:
                self.assertAlmostEqual(value, expected)
        for _, four in pairs:
            four["otherBusyPct"] = 20
        self.assertFalse(h.worker_pair_summary(pairs, 5)["comparable"])
        self.assertFalse(h.worker_pair_summary([(None, pairs[0][1])], 5)["comparable"])

    def test_both_costs_improve_but_scaling_regresses(self):
        for r in self.records:
            if r["phase"] == "timing" and r["arm"] == "candidate" and r["workers"] == 8:
                r["windowP95Ms"] *= 1.1
        result = self.evaluate()
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("production/five/windowScaling", [x["at"] for x in result["issues"]])

    def test_cpu_regression(self):
        for r in self.records:
            if r["phase"] == "timing" and r["arm"] == "candidate":
                r["cpuMs"] *= 2
        self.assertEqual(self.evaluate()["status"], "FAIL")

    def test_no_cost_reduction_claim_from_incomplete_evidence(self):
        del self.records[1]["metrics"]["llcMissesPerRow"]
        self.assertEqual(self.evaluate()["status"], "HOLD")

    def test_collisions_not_solved(self):
        self.records[0]["checks"]["workCoverage"] = False
        self.assertEqual(self.evaluate()["status"], "FAIL")

    def test_single_physical_excursion_even_with_green_summary(self):
        self.records[4]["values"]["finalStrain"] = 2.5
        self.assertEqual(self.evaluate()["status"], "FAIL")

    def test_early_physical_failure_survives_partial_capture(self):
        r = dict(self.records[4], passed=False, cpuMs=None)
        self.assertEqual(self.evaluate([r])["status"], "FAIL")

    def test_soft_export_preserves_observables_and_raw_files(self):
        for name in ("summary.json", "five-8-0.log", "five-8-0.csv", "five-8-profile.log"):
            (self.root / name).write_text("fixture", encoding="ascii")
        row = dict(
            case="five",
            arm="production",
            workers=8,
            rep=0,
            gate={"status": "PASS"},
            fullP95Ms=1,
            windowP95Ms=2,
            otherBusyPct=0,
            cpuProcessMsPerFrame=3,
            physicalValues=dict.fromkeys(h.OBSERVABLES["five"], 1),
        )
        result = dict(planSha256=h.digest(self.plan_path), runs=[row], profiles=[row])
        for stage in (*h.DEVELOPMENT_STAGES, "release"):
            result.update(stage=stage, complete=(stage != "release"))
            with self.assertRaises(ValueError):
                h.export_soft(self.root, result, self.plan, "production")
        result.update(stage="release", complete=True)
        h.export_soft(self.root, result, self.plan, "production")
        evidence = self.root / "evidence.json"
        quality, = [r for r in h.read(evidence)["records"] if r["phase"] == "quality"]
        self.assertNotIn("fourSweeps", quality["checks"])
        self.assertNotIn("singlePublication", quality["checks"])
        obs = h.read(evidence)["records"][0]
        self.assertEqual(obs["values"], row["physicalValues"])
        self.assertEqual(obs["source"], "five-8-0.csv")
        self.assertEqual(h.run_gate(self.plan_path, [evidence])["status"], "HOLD")

    def test_traffic_over_budget_and_zero_baseline(self):
        for r in self.records:
            if r["phase"] == "profile":
                r["metrics"]["copiedBytes"] = 1 if r["arm"] == "candidate" else 0
        self.assertEqual(self.evaluate()["status"], "FAIL")

    def test_imbalance_precludes_acceptance(self):
        for r in self.records:
            if r["phase"] == "timing" and r["arm"] == "candidate":
                r["otherBusyPct"] += 20
        self.assertEqual(self.evaluate()["status"], "HOLD")

    def test_anchor_must_be_measured_when_different(self):
        self.plan["identities"]["anchor"]["solver.bin"] = "1" * 64
        self.plan_path.unlink()
        h.save(self.plan_path, self.plan)
        self.assertEqual(self.evaluate()["status"], "HOLD")

    def test_overlapping_or_double_counted_receipts(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.evaluate(self.records + [self.records[0]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.evaluate(self.records + [self.records[4]])

    def test_separate_instrumentation_sources(self):
        checks = self.records[0]["checks"]
        self.records.append(dict(self.records[0], checks={"actualBackend": checks.pop("actualBackend")}))
        self.assertEqual(self.evaluate()["status"], "PASS")
        self.source.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            h.run_gate(self.plan_path, [self.input])

    def test_equal_arms_have_no_primary_win(self):
        for r in self.records:
            if r["phase"] == "timing" and r["arm"] == "candidate":
                r["windowP95Ms"] = 10 / r["workers"]
        self.assertEqual(self.evaluate()["status"], "HOLD")

    def test_cuda_needs_device_counters_and_rigid_single_worker(self):
        p = h.template("rigid", "cuda")
        self.assertIn("deviceLocality", p["axes"])
        self.assertIn("readback", p["axes"])
        self.assertIn("sparse", p["workloads"])
        self.assertIn(1, h.workers("pressure1548"))


class RegisteredWorkers(GateFixture):
    def register(self):
        self.plan["workerCounts"] = {case: [1, 4, 8] for case in h.SOFT}
        self.plan_path.unlink()
        h.save(self.plan_path, self.plan)

    def test_missing_registered_single_worker_is_hold(self):
        self.register()
        result = self.evaluate()
        self.assertEqual(result["status"], "HOLD")
        self.assertTrue(any(issue["at"].startswith("production/five/1") for issue in result["issues"]))

    def test_complete_single_worker_receipts_and_scaling_are_consumed(self):
        self.register()
        additions = []
        for row in self.records:
            if row["workers"] != 4:
                continue
            one = dict(row, workers=1)
            if one["phase"] == "timing":
                one["windowP95Ms"] *= 4
                one["fullP95Ms"] *= 4
            additions.append(one)
        self.records.extend(additions)
        for row in self.records:
            if row["phase"] == "timing":
                rep = row["round"]
                order = (1, 4, 8) if rep % 2 == 0 else (8, 4, 1)
                slot = int((row["arm"] == "candidate") ^ bool(rep % 2))
                row["order"] = 6 * rep + 2 * order.index(row["workers"]) + slot
        result = self.evaluate()
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(len(result["workerScaling"]), 6)
        self.assertTrue(all(r["comparable"] and r["physics"] and r["workers"] == [1, 4]
                            for r in result["workerScaling"]))

    def test_worker_registration_cannot_remove_or_invent_counts(self):
        for values in ([1, 8], [1, 4, 4, 8], [1, 2, 4, 8], [1.0, 4, 8]):
            self.plan["workerCounts"] = {case: values for case in h.SOFT}
            with self.assertRaisesRegex(ValueError, "worker counts"):
                h.validate_plan(self.plan)
        self.plan["workerCounts"] = {"five": [1, 4, 8]}
        with self.assertRaisesRegex(ValueError, "every workload"):
            h.validate_plan(self.plan)

    def test_collector_respects_registered_forward_and_reverse_counts(self):
        import benchmark_avbd_dense_scaling as collector
        self.register()
        self.assertEqual(collector.acquisition_workers("five"), (4, 8))
        self.assertEqual(collector.acquisition_workers("five", self.plan), (1, 4, 8))
        self.assertEqual(collector.acquisition_workers("five", self.plan, 1), (8, 4, 1))
        self.assertEqual(h.workers("five"), (4, 8))
        self.assertEqual(h.workers("pressure1548"), (1, 4, 8))

    def test_registered_collector_acquires_and_exports_single_worker(self):
        import benchmark_avbd_dense_scaling as collector
        self.register()
        sdks = {}
        for arm in ("production", "candidate"):
            sdk = self.root / ("sdk-" + arm)
            sdk.mkdir()
            library = "PhysX_64.dll" if os.name == "nt" else ("libPhysX_64.dylib" if sys.platform == "darwin" else "libPhysX.so")
            (sdk / library).write_bytes(arm.encode())
            for kind in ("Surface", "Volume"):
                name = "SnippetDeformable" + kind + "AVBD" + ("_64.exe" if os.name == "nt" else "")
                (sdk / name).write_bytes(b"collector fixture only")
            sdks[arm] = sdk
        self.plan["identities"] = {arm: collector.digest(path) for arm, path in sdks.items()}
        self.plan["identities"]["anchor"] = self.plan["identities"]["production"]
        self.plan_path.unlink()
        h.save(self.plan_path, self.plan)
        calls = []
        def acquire(sdk, out, case, workers, rep, profile, timeout, registered=False, iterations=None):
            self.assertTrue(registered)
            self.assertEqual(iterations, self.plan["iterationBudgets"][case])
            calls.append((case, workers, rep, profile))
            stem = f"{case}-{workers}-" + ("profile" if profile else str(rep))
            (out / (stem + ".log")).write_text("synthetic collector fixture; no real physics qualification\n")
            if not profile:
                (out / (stem + ".csv")).write_text("fixture raw artifact\n")
            return dict(case=case, workers=workers, rep=rep, gate=dict(status="PASS"),
                meanMs=10/workers, windowMs=10/workers, fullP95Ms=10/workers,
                windowP95Ms=10/workers, cpuProcessMsPerFrame=10, otherBusyPct=0,
                physicalValues=dict.fromkeys(h.OBSERVABLES[case], 1))
        out = self.root / "collector-out"
        args = ["collector", str(sdks["production"]), str(out), "--compare-sdk", str(sdks["candidate"]),
                "--pairs", "6", "--cases", "five", "--harness-plan", str(self.plan_path)]
        with mock.patch.object(collector, "run", side_effect=acquire), mock.patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(), 0)
        self.assertEqual(collections.Counter((w, profile) for _, w, _, profile in calls),
                         {(w, phase): (6 if phase else 12) for w in (1, 4, 8) for phase in (False, True)})
        evidence = h.read(out / "evidence.json")
        self.assertEqual({r["workers"] for r in evidence["records"] if r["phase"] == "timing"}, {1, 4, 8})
        self.assertEqual(h.run_gate(self.plan_path, [out / "evidence.json"])["status"], "HOLD")


class DiagnosticCompanions(GateFixture):
    """Identity fixtures only; these files do not constitute physics evidence."""

    def companion(self, arm):
        folder = self.root / ("diagnostic-" + arm)
        folder.mkdir()
        binary = folder / "solver.bin"
        binary.write_bytes((arm + "-instrumented").encode())
        source = folder / "source.cpp"
        source.write_text("// identity fixture only\n")
        patch = folder / "review.patch"
        patch.write_text("fixture diff; no real solver qualification\n")
        proof = folder / "validation.json"
        h.save(proof, dict(status="PASS", scope="verifier fixture only"))
        manifest = folder / "companion.json"
        h.save(manifest, dict(kind="avbd-diagnostic-companion-v1", originIdentities=self.plan["identities"][arm],
            binaries=[binary.name], instrumentedFiles=[binary.name],
            review=dict(reviewer="test fixture", scope="identity binding only", limitations="no numerical qualification"),
            sourceArtifacts={source.name: h.digest(source)}, reviewedDiffs={patch.name: h.digest(patch)},
            validationArtifacts={proof.name: h.digest(proof)}))
        return manifest

    def register(self):
        manifests = {arm: self.companion(arm) for arm in ("production", "candidate")}
        self.plan["diagnostics"] = {arm: h.diagnostic_identity(path, self.plan["identities"][arm])
                                    for arm, path in manifests.items()}
        self.plan_path.unlink()
        h.save(self.plan_path, self.plan)
        return manifests

    def evaluate_profiles(self):
        self.evaluate([r for r in self.records if r["phase"] != "profile"])
        profile = self.root / "profiles.json"
        doc = dict(planSha256=h.digest(self.plan_path), environment=self.plan["environment"], reference="production",
            originIdentities={arm: self.plan["identities"][arm] for arm in ("production", "candidate")},
            identities={arm: self.plan["diagnostics"][arm]["identities"] for arm in ("production", "candidate")},
            diagnostics={arm: self.plan["diagnostics"][arm]["sha256"] for arm in ("production", "candidate")},
            artifacts={self.source.name: h.digest(self.source)}, records=[r for r in self.records if r["phase"] == "profile"])
        h.save(profile, doc)
        return profile

    def test_real_diagnostic_ids_can_supply_registered_profiles(self):
        self.register()
        profile = self.evaluate_profiles()
        self.assertEqual(h.run_gate(self.plan_path, [self.input, profile])["status"], "PASS")

    def test_freeze_binds_diagnostics_before_acquisition(self):
        manifests = {arm: self.companion(arm) for arm in ("production", "candidate")}
        spec = h.read(self.root / "spec.json")
        spec["diagnostics"] = {arm: str(path) for arm, path in manifests.items()}
        proposal, locked = self.root / "proposal.json", self.root / "with-diagnostics.json"
        h.save(proposal, spec)
        with contextlib.redirect_stdout(io.StringIO()):
            h.freeze(proposal, locked)
        p = h.read(locked)
        h.validate_diagnostics(p)
        self.assertEqual(set(p["diagnostics"]), {"production", "candidate"})

    def test_companion_cannot_supply_timing_or_quality(self):
        self.register()
        profile = self.evaluate_profiles()
        original = h.read(profile)
        for phase in ("timing", "quality"):
            altered = dict(original, records=[next(r for r in self.records if r["phase"] == phase)])
            path = self.root / (phase + "-wrong-phase.json")
            h.save(path, altered)
            with self.assertRaisesRegex(ValueError, "profile only"):
                h.run_gate(self.plan_path, [self.input, path])

    def test_actual_image_cannot_be_relabelled_as_timing_image(self):
        self.register()
        profile = self.evaluate_profiles()
        doc = h.read(profile)
        doc["identities"] = doc["originIdentities"]
        altered = self.root / "relabelled.json"
        h.save(altered, doc)
        with self.assertRaisesRegex(ValueError, "actual diagnostic"):
            h.run_gate(self.plan_path, [self.input, altered])

    def test_wrong_origin_or_unregistered_manifest_rejected(self):
        self.register()
        profile = self.evaluate_profiles()
        for field in ("originIdentities", "diagnostics"):
            doc = h.read(profile)
            doc[field]["candidate"] = {} if field == "originIdentities" else "0" * 64
            altered = self.root / (field + "-wrong.json")
            h.save(altered, doc)
            with self.assertRaises(ValueError):
                h.run_gate(self.plan_path, [self.input, altered])

    def test_reviewed_artifact_changes_invalidate_locked_binding(self):
        manifests = self.register()
        profile = self.evaluate_profiles()
        (manifests["candidate"].parent / "review.patch").write_text("changed after lock\n")
        with self.assertRaisesRegex(ValueError, "diagnostic artifact changed"):
            h.run_gate(self.plan_path, [self.input, profile])

    def test_actual_diagnostic_binary_changes_invalidate_lock(self):
        manifests = self.register()
        profile = self.evaluate_profiles()
        (manifests["candidate"].parent / "solver.bin").write_bytes(b"changed after lock")
        with self.assertRaisesRegex(ValueError, "binding changed"):
            h.run_gate(self.plan_path, [self.input, profile])

    def test_undeclared_binary_changes_and_failed_validation_rejected(self):
        manifest = self.companion("candidate")
        doc = h.read(manifest)
        doc["instrumentedFiles"] = []
        altered = manifest.parent / "undeclared.json"
        h.save(altered, doc)
        with self.assertRaisesRegex(ValueError, "binary changes"):
            h.diagnostic_identity(altered, self.plan["identities"]["candidate"])
        proof = manifest.parent / "failed-validation.json"
        h.save(proof, dict(status="FAIL"))
        doc = h.read(manifest)
        doc["validationArtifacts"] = {proof.name: h.digest(proof)}
        altered = manifest.parent / "failed.json"
        h.save(altered, doc)
        with self.assertRaisesRegex(ValueError, "validation did not pass"):
            h.diagnostic_identity(altered, self.plan["identities"]["candidate"])

    def test_companion_does_not_grant_cuda_device_execution(self):
        p = h.template("shared", "cuda")
        self.plan.update(scope=p["scope"], backend=p["backend"])
        self.plan["iterationBudgets"] = p["iterationBudgets"]
        self.plan["workloads"] = dict.fromkeys(p["workloads"], "fixed fixture and window")
        self.plan["qualityLimits"] = p["qualityLimits"]
        for limits in self.plan["qualityLimits"].values():
            for bounds in limits.values():
                bounds["max"] = 2
        self.plan["axes"] = p["axes"]
        for axis in self.plan["axes"].values():
            axis["definition"] = "counter fixture, no actual device evidence"
        self.register()
        profile = self.evaluate_profiles()
        result = h.run_gate(self.plan_path, [self.input, profile])
        self.assertEqual(result["status"], "HOLD")
        self.assertTrue(any(issue["reason"] == "deviceExecuted" for issue in result["issues"]))


if __name__ == "__main__":
    unittest.main()
