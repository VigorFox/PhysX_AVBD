"""Verify coverage classification and measured examples without launching a solver."""
import contextlib
import io
import subprocess
import unittest
from unittest import mock

import check_avbd_rejections as probes
import plot_avbd_chainmail as chainmail
from run_joint_impact_stress import energy_metrics
import run_snippet_avbd_migrations as migrations


class JointEnergyTests(unittest.TestCase):
    def test_recovery_after_loss_excludes_launch_and_gravity(self):
        rows = [
            dict(frame=0, shots=0, supplied=100, kinetic=0, potential=100),
            dict(frame=119, shots=0, supplied=100, kinetic=60, potential=20),
            dict(frame=120, shots=1, supplied=300, kinetic=250, potential=30),
            dict(frame=121, shots=1, supplied=300, kinetic=266, potential=20),
        ]
        self.assertEqual(energy_metrics(rows[:3])['max_recovery_j'], 0)
        metrics = energy_metrics(rows)
        self.assertEqual(metrics['max_recovery_j'], 6)
        self.assertAlmostEqual(metrics['max_recovery_fraction'], .02)
        self.assertEqual(metrics['peak_fraction_frame'], 121)

    def test_missing_projectile(self):
        with self.assertRaises(ValueError):
            energy_metrics([dict(frame=120, shots=0, supplied=100, kinetic=0, potential=100)])


class MigrationTests(unittest.TestCase):
    gate = ("[AVBD_GATE] schema=1 snippet=SnippetDeformableSurfaceAVBD solver=avbd "
            "case=stretch frames=180 completedFrames=180 status=PASS reason=none "
            "capability=SUPPORTED validation=GATED fatalErrors=0 nonFinite=0")

    def check(self, output, case="stretch", code=0, expected=0):
        result = subprocess.CompletedProcess([], code, stdout=output, stderr="")
        with mock.patch.object(migrations.avbd_benchmark_host, "find_snippet", return_value="snippet"), \
                mock.patch.object(subprocess, "run", return_value=result), \
                contextlib.redirect_stdout(io.StringIO()):
            return migrations.run(".", "surface", "avbd", case, 180, expected, 5)

    def test_identity_and_frame_count(self):
        self.assertTrue(self.check(self.gate))
        for old, new in (("=avbd", "=pgs"), ("SurfaceAVBD", "VolumeAVBD"), ("stretch", "ground"),
                         ("frames=180", "frames=90"), ("completedFrames=180", "completedFrames=0"),
                         ("validation=GATED", "validation=PLANNED"), ("fatalErrors=0", "fatalErrors=1")):
            with self.subTest(field=old):
                self.assertFalse(self.check(self.gate.replace(old, new)))

    def test_invalid_run(self):
        self.assertFalse(self.check(self.gate, code=1))
        self.assertFalse(self.check(self.gate + "\n" + self.gate))
        self.assertFalse(self.check("sdk.cpp (11) : invalid operation : error\n" + self.gate))

    def test_unsupported_requires_the_right_capability(self):
        gate = ("[AVBD_GATE] schema=1 snippet=SnippetDeformableSurfaceAVBD solver=avbd "
                "case=world-pin status=ERROR reason=cpu_surface_attachment_not_implemented "
                "capability=UNSUPPORTED validation=GATED")
        self.assertTrue(self.check(gate, "world-pin", 3, 3))
        self.assertFalse(self.check(gate, "world-pin", 3, 0))
        self.assertFalse(self.check(gate.replace("attachment", "sleep"), "world-pin", 3, 3))
        self.assertFalse(self.check(gate + "\nsdk.cpp (14) : internal error : x", "world-pin", 3, 3))

    def test_damping_probe_requires_a_completed_damped_run(self):
        case = "stretch-damped"
        fault = ("sdk.cpp (42) : invalid operation : AVBD could not verify the local "
                 "contact/material domain; step not published.")
        output = "\n".join([probes.REJECTION, "[AVBD_MEMBRANE] elasticityDamping=0.100000001", fault,
                            "[AVBD_GATE] schema=1 snippet=SnippetDeformableSurfaceAVBD solver=avbd "
                            "case=stretch-damped frames=180 completedFrames=0 status=FAIL "
                            "reason=initialization_or_fetch nonFinite=0 fatalErrors=1 "
                            "validation=GATED mutationReadback=1"])
        self.assertFalse(probes.rejected(case, 1, output))
        good = "[AVBD_MEMBRANE] elasticityDamping=0.100000001\n" + self.gate.replace("case=stretch", "case=" + case)
        self.assertTrue(probes.rejected(case, 0, good))
        self.assertFalse(probes.rejected(case, 1, good))
        for change in (good + "\n" + fault, good.replace("completedFrames=180", "completedFrames=1"),
                       good.replace("0.100000001", "0"), good + "\n" + probes.REJECTION,
                       good.replace(case, "stretch"), good + "\n" + good):
            self.assertFalse(probes.rejected(case, 0, change))

    def test_pair_recovery_requires_both_runs(self):
        cases = [(case, frames, expected) for case, frames, expected in migrations.MATRICES["volume"][1]
                 if case in ("soft-soft-unloaded", "soft-soft-recovery")]
        self.assertCountEqual(cases, [("soft-soft-unloaded", 360, 0), ("soft-soft-recovery", 360, 0)])
        passed = self.gate.replace("SurfaceAVBD", "VolumeAVBD").replace("stretch", "soft-soft-unloaded").replace("180", "360")
        failed = passed.replace("soft-soft-unloaded", "soft-soft-recovery").replace(
            "status=PASS reason=none", "status=FAIL reason=physical_contract")
        with mock.patch.object(migrations.avbd_benchmark_host, "find_snippet", return_value="snippet"), \
                mock.patch.object(subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            run.return_value = subprocess.CompletedProcess([], 0, stdout=passed, stderr="")
            self.assertTrue(migrations.run(".", "volume", "avbd", "soft-soft-unloaded", 360, 0, 5))
            self.assertFalse(migrations.run(".", "volume", "avbd", "soft-soft-recovery", 360, 0, 5))
            run.return_value = subprocess.CompletedProcess([], 1, stdout=failed, stderr="")
            self.assertFalse(migrations.run(".", "volume", "avbd", "soft-soft-recovery", 360, 0, 5))

    def test_volume_rejection_requires_unsupported_material(self):
        case = "ground-corotational"
        record = ("sdk.cpp (42) : invalid operation : AVBD encountered invalid solver data "
                  "or an unsupported configuration. Step not published.\n"
                  "[AVBD_GATE] schema=1 snippet=SnippetDeformableVolumeAVBD solver=avbd "
                  "case=ground-corotational frames=180 completedFrames=0 status=FAIL "
                  "reason=initialization_or_fetch nonFinite=0 fatalErrors=1 "
                  "validation=GATED mutationReadback=1")
        material = "[AVBD_VOLUME_MATERIAL] model=corotational elasticityDamping=0\n"
        output = material + probes.VOLUME_REJECTION + "\n" + record
        self.assertTrue(probes.rejected(case, 1, output))
        self.assertFalse(probes.rejected(case, 1, material + record))
        self.assertFalse(probes.rejected(case, 1, output.replace("completedFrames=0", "completedFrames=180")))

    def test_initial_overlap_must_recover_without_launch(self):
        text = "[AVBD_C01B] preStep intersecting=6 minCoveringHangingSdf=-0.1"
        fields = {"boxPeakY": "3.08"}
        self.assertNotIn("rigid-on-soft", probes.VOLUMES)
        self.assertTrue(migrations.overlap_witness(text, fields))
        self.assertFalse(migrations.overlap_witness(text.replace("=6", "=0"), fields))
        self.assertFalse(migrations.overlap_witness(text.replace("-0.1", "nan"), fields))
        self.assertFalse(migrations.overlap_witness(text, {"boxPeakY": "5.89"}))
        self.assertFalse(migrations.overlap_witness(text, {}))


class ImpactTests(unittest.TestCase):
    gate = ("[AVBD_GATE] schema=1 snippet=SnippetChainmail case=impact solver=avbd frames=600 "
            "completedFrames=600 capability=SUPPORTED status=PASS gridBodies=900 jointCount=1740 "
            "reboundRise=10 firstContactFrame=156")

    def test_missing_and_invalid_samples_cannot_produce_a_plot(self):
        for text in ("", self.gate, self.gate + "\n[CHAINMAIL_GRID] 1 30 30 0 0 0",
                     self.gate + "\n[CHAINMAIL_PROGRESS] frame=1 ballX=1 ballY=nan ballZ=0 centerY=0 contacts=0"):
            with self.assertRaises(ValueError):
                chainmail.sample(text)


if __name__ == "__main__":
    unittest.main()
