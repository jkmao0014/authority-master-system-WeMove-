"""P54-AI no-update preflight and split/normalization protection tests."""
import copy
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import grouped_physical_generalization as a


class GroupedPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.configure()
        cls.graphs, cls.pairs, cls.registry, cls.groups, cls.inputs = a.load_source()
        cls.original = a.audit.sha(cls.graphs)
        cls.folds = a.split_folds(cls.graphs, cls.groups)
        cls.data = [a.fold_data(cls.graphs, cls.pairs, f) for f in cls.folds]

    def test_fixed_three_folds_six_components(self):
        self.assertEqual(len(self.folds), 3)
        self.assertTrue(all(len(f['heldoutComponentIds']) == 6 for f in self.folds))

    def test_each_route_heldout_once(self):
        self.assertEqual(a.CounterIds(self.folds), a.CounterIdsFromGraphs(self.graphs))

    def test_whole_expanded_closure_isolation(self):
        for fold in self.folds:
            tr = {self.groups[c] for c in fold['optimizationCandidateIds']}
            ho = {self.groups[c] for c in fold['heldoutCandidateIds']}
            self.assertTrue(tr.isdisjoint(ho))

    def test_label_blind_split(self):
        altered = copy.deepcopy(self.graphs)
        for g in altered:
            g['labels']['classificationRaw'][0] = 1-g['labels']['classificationRaw'][0]
            g['labels']['regressionRaw'] = [999.]*4
        self.assertEqual(a.split_folds(altered, self.groups), self.folds)

    def test_fold_determinism(self):
        self.assertEqual(a.split_folds(self.graphs, self.groups), self.folds)

    def test_pairs_cannot_cross_folds(self):
        for d in self.data:
            self.assertEqual(len(d['trainPairs'])+len(d['heldoutPairs']), 74)

    def test_fold_normalizer_ids_only_optimization(self):
        for fold, d in zip(self.folds, self.data):
            self.assertEqual(d['normalization']['candidateIds'], fold['optimizationCandidateIds'])
            self.assertFalse(d['normalization']['heldoutOrValidationUsed'])

    def test_heldout_extreme_values_do_not_fit_normalizer(self):
        fold = self.folds[0]
        altered = copy.deepcopy(self.graphs)
        for g in altered:
            if g['candidateId'] in fold['heldoutCandidateIds']:
                g['globalRaw'] = [10000.]*136
                g['labels']['regressionRaw'] = [10000. if x is not None else None for x in g['labels']['regressionRaw']]
        self.assertEqual(a.fold_data(altered, self.pairs, fold)['normalization'], self.data[0]['normalization'])

    def test_injected_heldout_normalization_refused(self):
        fold, d = self.folds[0], self.data[0]
        with self.assertRaises(ValueError):
            a.fit_fold_normalizer(d['train']+[d['heldout'][0]], fold['optimizationCandidateIds'])

    def test_original_graph_and_labels_unchanged(self):
        self.assertEqual(a.audit.sha(self.graphs), self.original)

    def test_original_validation_read_refused(self):
        with a.train_source_guard(), self.assertRaises(ValueError):
            (a.ROOT/a.audit.GRAPH/'validation-new.jsonl').read_text()

    def test_test_read_refused(self):
        with a.train_source_guard(), self.assertRaises(ValueError):
            Path('test-sealed-new.jsonl').read_text()

    def test_unknown_method_seed_refused(self):
        with self.assertRaises(ValueError):
            a.build_model('validation-selected', self.registry, a.SEEDS[0])
        with self.assertRaises(ValueError):
            a.build_model(a.METHODS[0], self.registry, 99)

    def test_baseline_has_spatial_sequence_not_global_only(self):
        m = a.build_model(a.METHODS[0], self.registry, a.SEEDS[0])
        self.assertTrue(hasattr(m, 'node_in') and hasattr(m, 'visit_sequence'))
        self.assertFalse(any(hasattr(m, k) for k in ('messages', 'updates', 'edge_emb')))

    def test_common_named_initial_tensors_identical(self):
        for seed in a.SEEDS:
            baseline = a.build_model(a.METHODS[0], self.registry, seed).state_dict()
            gnn = a.build_model(a.METHODS[1], self.registry, seed).state_dict()
            self.assertTrue(all(torch.equal(v, gnn[k]) for k, v in baseline.items()))

    def test_all_twelve_preflight_losses_and_gradients_finite_no_updates(self):
        with patch.object(torch.optim, 'Adam', side_effect=AssertionError('preflight optimizer forbidden')):
            for fold, d in zip(self.folds, self.data):
                for seed in a.SEEDS:
                    batch = a.make_batch(d['train'], seed)
                    for method in a.METHODS:
                        model = a.build_model(method, self.registry, seed)
                        before = a.state_hash(model)
                        out = model(batch)
                        self.assertEqual(tuple(out['capture'].shape), (len(d['train']),))
                        self.assertEqual(tuple(out['regression'].shape), (len(d['train']), 4))
                        loss, _ = a.objective(out, batch, d['trainPairs'], fold['optimizationCandidateIds'])
                        grads = torch.autograd.grad(loss, tuple(model.parameters()))
                        self.assertTrue(torch.isfinite(loss) and all(torch.isfinite(g).all() for g in grads))
                        self.assertEqual(before, a.state_hash(model))
                        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_heldout_in_optimization_batch_refused(self):
        fold, d = self.folds[0], self.data[0]
        batch = a.make_batch(d['train'], a.SEEDS[0])
        model = a.build_model(a.METHODS[0], self.registry, a.SEEDS[0])
        out = model(batch)
        batch['candidateId'][0] = fold['heldoutCandidateIds'][0]
        with self.assertRaises(ValueError):
            a.objective(out, batch, d['trainPairs'], fold['optimizationCandidateIds'])

    def test_baseline_ignores_edges_but_GNN_consumes_them(self):
        batch = a.make_batch(self.data[0]['train'], a.SEEDS[0])
        altered = copy.deepcopy(batch)
        altered['edgeAttr'] = altered['edgeAttr']+1
        for method in a.METHODS:
            model = a.build_model(method, self.registry, a.SEEDS[0])
            with torch.no_grad():
                x, y = model(batch), model(altered)
            same = all(torch.equal(x[k], y[k]) for k in x)
            self.assertEqual(same, method == a.METHODS[0])

    def test_bounded_final_only_protocol(self):
        self.assertEqual((len(a.run_ids()), a.SPEC['updates'], a.SPEC['maximumOptimizerSteps']), (12, 300, 3600))
        self.assertIn('no holdout evaluation during training', a.SPEC['endpoint'])

    def test_no_physics_validation_test_or_promotion_authority(self):
        self.assertFalse(any(a.SPEC[k] for k in ('newPhysicalRuns', 'oldValidationLabelsParsed', 'reservedValidationLabelsParsed',
                                                'testOpened', 'automaticWebPromotion', 'formalTrainingEligible')))

    def test_fixed_batch_order_across_methods(self):
        for d in self.data:
            for seed in a.SEEDS:
                self.assertEqual(a.make_batch(d['train'], seed)['candidateId'], a.make_batch(d['train'], seed)['candidateId'])

    def test_finite_normalized_train_and_heldout(self):
        for d in self.data:
            a.audit.finite([d['train'], d['heldout'], d['normalization']])

    def test_source_hashes_preserved(self):
        self.assertTrue(all(a.audit.file_sha(a.ROOT/f) == h for f, h in self.inputs.items()))


if __name__ == '__main__':
    unittest.main()
