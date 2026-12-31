"""Counter semantics and missing-path handling; no SDK or performance claims."""
import unittest
import benchmark_avbd_dense_scaling as b


class DevelopmentStages(unittest.TestCase):
    def fixture(self, code=0, status='PASS reason=none', separation=59):
        lines = ['[AVBD_VOLUME_ROUTE] model=particle3 iterations=8',
                 '[AVBD_GATE] solver=avbd snippet=SnippetDeformableVolumeAVBD case=visual-showcase '
                 'capability=SUPPORTED nonFinite=0 fatalErrors=0 completedFrames=360 status=' + status,
                 '[FIVE_REBOUND] pair=cone-ground contactFrame=1 departureFrame=2',
                 '[FIVE_REBOUND] pair=prism-sphere contactFrame=45 departureFrame=0']
        if separation is not None:
            lines.append(f'[FIVE_CONTACT_RESIDENCE] pair=prism-sphere firstEntry=45 sustainedExit={separation}')
        return b.observe('five', lines, code, 'fixture')

    def test_separation_requires_a_measured_exit_after_impact(self):
        for exit_frame, expected in [(0, 'FAIL'), (45, 'FAIL'), (361, 'FAIL'), (None, 'HOLD'), (59, 'PASS')]:
            row = self.fixture(separation=exit_frame)
            self.assertEqual(b.development_decision('coverage', [row])['status'], expected)

    def test_collect_with_known_defect_without_promoting(self):
        row = self.fixture()
        result = b.development_decision('coverage', [row])
        self.assertEqual(result['status'], 'PASS')
        self.assertFalse(result['releaseEligible'])
        self.assertEqual(result['issues'][0]['check'], 'prism-sphere.departure')
        self.assertEqual(b.development_decision('quality', [row])['status'], 'FAIL')
        with self.assertRaises(ValueError):
            b.development_decision('release', [row])

    def test_only_completed_quality_failure_is_nonblocking(self):
        row = self.fixture(1, 'FAIL reason=physical_contract')
        self.assertEqual(b.development_decision('coverage', [row])['status'], 'PASS')
        row['coverage']['completed'] = False
        self.assertEqual(b.development_decision('coverage', [row])['status'], 'FAIL')
        for sample in (self.fixture(1, 'FAIL reason=runtime_error'), self.fixture(3),
                       b.observe('five', [], 0, 'empty')):
            self.assertEqual(b.development_decision('safety', [sample])['status'], 'FAIL')


class ProfileCounters(unittest.TestCase):
    def fixture(self, span=0, waves=0):
        rows=[]
        for _ in range(150):
            rows.extend([
                '[AVBD_COMMON_FRAME] iterations=4 bdf=1 poseForcePublications=1',
                '[AVBD_LOCAL_DISPATCH] queuePeak=8 primalMaxRows=256 primalMaxBlocks=32',
                f'[AVBD_LOCAL_STAGE] stage=0 spanMs={span} taskMs=6 waves={waves}',
                '[AVBD_LOCAL_TILES] jobs=0',
                '[AVBD_LOCAL_PREPARE] part=4 ms=7',
                '[AVBD_LOCAL_PROFILE] warmMs=0.4 colorMs=0.2 backendMs=10',
                '[AVBD_BLOCK_DOF] mixedContactRows=3 nodalMaterialRows=20 particle3=25',
                '[AVBD_BOUNDED_PROFILE] contactPackMs=0.7 packMs=5.2'])
        return rows

    def test_unused_legacy_primal_is_missing_not_zero(self):
        r=b.profile_metrics(self.fixture(),'cloth',150,4,'fixture')
        self.assertIsNone(r['primalSpanMs'])
        self.assertIsNone(r['primalConcurrency'])
        self.assertEqual(r['primalWaves'],0)
        self.assertIn('Legacy stage 0',r['profileScopes']['primalSpanMs'])

    def test_registered_budget_is_measured_on_every_frame_and_dense_node(self):
        rows = [s.replace("iterations=4", "iterations=8").replace("particle3=25", "particle3=100 nodalSolves=800")
                for s in self.fixture()] + ["[DRAPE_GRID] vertices=25"]
        record = b.profile_metrics(rows, "dense", 150, 4, "fixture", 8)
        self.assertEqual(record["actualIterations"], 8)
        for old, new in [("iterations=8", "iterations=4"), ("nodalSolves=800", "nodalSolves=400"),
                         ("poseForcePublications=1", "poseForcePublications=2")]:
            with self.assertRaises(ValueError):
                b.profile_metrics([s.replace(old, new) for s in rows], "dense", 150, 4, "fixture", 8)

    def test_executed_legacy_counter_keeps_its_value_and_scope(self):
        r=b.profile_metrics(self.fixture(2,3),'cloth',150,4,'fixture')
        self.assertEqual(r['primalSpanMs'],2)
        self.assertEqual(r['primalConcurrency'],3)
        self.assertEqual(r['rowPreparationMs'],7)
        self.assertEqual(r['compileMs'],7)
        self.assertEqual(r['contactPackMs'],0.7)
        self.assertEqual(r['packMs'],5.2)
        self.assertIn('not pure graph',r['profileScopes']['compileMs'])

    def test_missing_nonfinite_or_out_of_bound_counters_rejected(self):
        missing=self.fixture();missing.remove('[AVBD_LOCAL_PREPARE] part=4 ms=7')
        for rows in (missing,
                     [s.replace('colorMs=0.2','colorMs=nan') for s in self.fixture()],
                     [s.replace('queuePeak=8','queuePeak=17') for s in self.fixture()]):
            with self.assertRaises(ValueError):b.profile_metrics(rows,'cloth',150,4,'fixture')

    def test_contiguous_preparation_prefix_is_explicit_or_missing(self):
        rows=self.fixture(2,3)
        self.assertIsNone(b.profile_metrics(rows,'cloth',150,4,'fixture')['contactAndNativePreparationMs'])
        rows.extend(['[AVBD_LOCAL_PREPARE] part=2 ms=1','[AVBD_LOCAL_PREPARE] part=3 ms=2']*150)
        r=b.profile_metrics(rows,'cloth',150,4,'fixture')
        self.assertEqual(r['contactAndNativePreparationMs'],10)
        self.assertIn('not pure NP',r['profileScopes']['contactAndNativePreparationMs'])


if __name__=='__main__':unittest.main()
