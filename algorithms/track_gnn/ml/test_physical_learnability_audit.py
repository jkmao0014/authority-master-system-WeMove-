"""Pure-function negatives and full frozen-evidence regression; no torch/Rapier."""
import copy
import unittest
import physical_learnability_audit as a


def graph(cid='a', captured=1, time=10.):
    return dict(candidateId=cid, reservedRole='train-new', poolId='pool', componentId='component',
        x=[[0.]*29, [1.]*29], nodeRaw=[[1, 0], [0, 1]], nodeModel=[1, 2], nodeMode=[0, 1],
        edgeIndex=[[0, 1]], edgeAttr=[[0.]*17], edgeType=[1], globalAttr=[0.]*136, globalRaw=[0.]*136,
        labels=dict(classificationRaw=[captured, 0], regressionRaw=[time if captured else None, 0, 0, 0],
                    regressionLossMask=[bool(captured), False, True, True]))


def prediction(g, p=.9, time=10.):
    return dict(candidateId=g['candidateId'], reservedRole=g['reservedRole'], poolId=g['poolId'],
        componentId=g['componentId'], captureProbability=p, regressionRaw=[time, 0, 0, 0],
        selectionValue=p*max(time, 0))


def pair():
    return dict(pairId='ab', candidateIds=['a', 'b'], componentId='component', mechanism='mechanism',
        usableObservedTimePair=True, firstMinusSecondSuccessfulTime=5.)


class UnitAudit(unittest.TestCase):
    def test_fingerprint_excludes_labels_and_candidate_identity(self):
        x, y = graph(), graph('b', 0)
        self.assertEqual(a.input_view(x), a.input_view(y))

    def test_fingerprint_observes_coordinates(self):
        x, y = graph(), graph()
        y['x'][0][2] = .25
        self.assertNotEqual(a.input_view(x), a.input_view(y))

    def test_fingerprint_observes_edges_and_categories(self):
        x, y = graph(), graph()
        y['edgeType'][0] = 2
        self.assertNotEqual(a.input_view(x), a.input_view(y))

    def test_float32_quantization_not_float64_false_difference(self):
        x, y = graph(), graph()
        x['x'][0][0], y['x'][0][0] = 1., 1.+1e-10
        self.assertEqual(a.input_view(x), a.input_view(y))

    def test_signed_zero_same_input(self):
        self.assertEqual(a.sha(a.float32([-0.])), a.sha(a.float32([0.])))

    def test_NaN_refused(self):
        with self.assertRaises(ValueError):
            a.float32([float('nan')])

    def test_infinity_refused(self):
        with self.assertRaises(ValueError):
            a.finite(dict(x=[float('inf')]))

    def test_capture_conflict_detected(self):
        self.assertEqual(a.collision_audit([graph(), graph('b', 0)])['contradictoryGroupCount'], 1)

    def test_success_time_conflict_detected(self):
        self.assertEqual(a.collision_audit([graph(), graph('b', time=15)])['contradictoryGroupCount'], 1)

    def test_global_only_collision_does_not_imply_full_collision(self):
        x, y = graph(), graph('b', 0)
        y['x'][0][0] = 2.
        self.assertEqual(a.collision_audit([x, y])['contradictoryGroupCount'], 0)
        self.assertEqual(a.collision_audit([x, y], True)['contradictoryGroupCount'], 1)

    def test_duplicate_prediction_refused(self):
        g = graph()
        with self.assertRaises(ValueError):
            a.prediction_map([g], [prediction(g), prediction(g)])

    def test_missing_prediction_refused(self):
        with self.assertRaises(ValueError):
            a.prediction_map([graph()], [])

    def test_wrong_role_refused(self):
        g = graph()
        p = prediction(g)
        p['reservedRole'] = 'validation-new'
        with self.assertRaises(ValueError):
            a.prediction_map([g], [p])

    def test_probability_range_refused(self):
        g = graph()
        with self.assertRaises(ValueError):
            a.prediction_map([g], [prediction(g, 1.1)])

    def test_nan_prediction_refused(self):
        g = graph()
        with self.assertRaises(ValueError):
            a.prediction_map([g], [prediction(g, float('nan'))])

    def test_selection_value_refused(self):
        g = graph()
        p = prediction(g)
        p['selectionValue'] = 0
        with self.assertRaises(ValueError):
            a.prediction_map([g], [p])

    def test_capture_accuracy_and_BA_differ(self):
        gs = [graph('a'), graph('b', 0), graph('c', 0)]
        m = a.metrics(gs, [prediction(g, .1) for g in gs], [])
        self.assertAlmostEqual(m['accuracy'], 2/3)
        self.assertEqual(m['balancedAccuracy'], .5)
        self.assertEqual(m['successTargets'], 1)

    def test_pair_direction_and_ratio(self):
        x, y = graph(time=15), graph('b', time=10)
        m = a.metrics([x, y], [prediction(x, time=12), prediction(y, time=13)], [pair()])
        self.assertEqual(m['pairConcordance'], 0)
        self.assertAlmostEqual(m['meanGapMagnitudeRatio'], .2)

    def test_pair_tie_half_credit(self):
        x, y = graph(time=15), graph('b', time=10)
        m = a.metrics([x, y], [prediction(x), prediction(y)], [pair()])
        self.assertEqual(m['pairConcordance'], .5)
        self.assertEqual(m['ties'], 1)

    def test_failure_not_successful_time_target(self):
        x, y = graph(time=15), graph('b', 0)
        with self.assertRaises(ValueError):
            a.metrics([x, y], [prediction(x), prediction(y)], [pair()])

    def test_topK_and_regret(self):
        x, y = graph(time=15), graph('b', 0)
        m = a.metrics([x, y], [prediction(x, .1), prediction(y, .99)], [])
        self.assertEqual(m['top1CaptureRate'], 0)
        self.assertEqual(m['top3AnyCaptureRate'], 1)
        self.assertEqual(m['meanRegretSeconds'], 15)

    def test_candidate_id_breaks_score_tie(self):
        x, y = graph(time=15), graph('b', 0)
        m = a.metrics([y, x], [prediction(y), prediction(x)], [])
        self.assertEqual(m['poolDetails'][0]['candidateId'], 'a')

    def test_train_range_no_refit(self):
        x, y = graph(), graph('b')
        y['globalAttr'][0] = 1
        before = copy.deepcopy([x, y])
        r = a.support_audit([x], [y], [str(i) for i in range(136)])
        self.assertEqual(r['outsideCounts'], {'0': 1})
        self.assertFalse(r['refit'])
        self.assertEqual([x, y], before)


class FrozenEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs, cls.pairs, cls.runs, cls.aa, cls.inputs = a.load_evidence()
        cls.before = a.sha(cls.graphs)
        cls.report = a.compute(cls.graphs, cls.pairs, cls.runs, cls.aa)

    def test_156_IDs_and_fixed_split(self):
        self.assertEqual([len(self.graphs[r]) for r in a.ROLES], [120, 36])
        self.assertEqual(len({g['candidateId'] for gs in self.graphs.values() for g in gs}), 156)

    def test_ten_frozen_states_no_new_inference(self):
        self.assertEqual(len(self.report['frozenPredictionComparisons']), 10)
        self.assertEqual(self.report['modelForwards'], 0)

    def test_reuse_capture_memorization_not_repeat_training(self):
        self.assertTrue(self.report['reusedSmallsetEvidence']['captureOnlyBothSeedsPassed'])
        self.assertEqual(self.report['optimizerSteps'], 0)

    def test_validation_effective_sample_limits(self):
        c = self.report['coverage']['validation-new']
        self.assertEqual((c['captured'], c['usefulPairs'], c['usefulPairComponents']), (8, 6, 2))

    def test_historical_inputs_not_changed(self):
        self.assertEqual(a.sha(self.graphs), self.before)
        self.assertTrue(all(a.file_sha(a.ROOT/f) == h for f, h in self.inputs.items()))

    def test_no_test_new_labels_or_promotion(self):
        self.assertFalse(any(self.report[k] for k in ('testOpened', 'newPhysicalRuns', 'webReplacementAuthorized', 'formalTrainingEligible')))
        self.assertFalse(self.report['decision']['highAccuracyGuaranteed'])

    def test_deterministic_recomputation(self):
        self.assertEqual(a.sha(self.report), a.sha(a.compute(self.graphs, self.pairs, self.runs, self.aa)))


if __name__ == '__main__':
    unittest.main()
