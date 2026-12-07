"""P54-AL real frozen-evidence tests; no optimizer, physics or heldout loss."""
import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import receiver_auxiliary_interface as a


class ReceiverAuxiliaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a.grouped.configure()
        cls.graphs, cls.pairs, cls.registry, cls.groups, cls.hashes, cls.folds, cls.cases = a.load_sources()
        cls.raw_hash = a.audit.sha(cls.graphs)
        cls.rows = a.extract_targets(cls.graphs, cls.cases)
        cls.by = a.target_map(cls.rows)
        cls.fold = cls.folds[0]
        cls.norm = a.fit_normalizer(cls.rows, cls.fold['optimizationCandidateIds'])
        cls.data = a.grouped.fold_data(cls.graphs, cls.pairs, cls.fold)
        cls.batch = a.grouped.make_batch(cls.data['train'], a.SPEC['seed'])

    def test_120_unique_corresponding_targets(self):
        self.assertEqual(len(self.rows), 120)
        self.assertEqual([r['candidateId'] for r in self.rows], [g['candidateId'] for g in self.graphs])

    def test_fixed_valid_label_counts(self):
        self.assertEqual([sum(r['regressionMask'][i] for r in self.rows) for i in range(3)], [39, 39, 37])
        labels = [r['classificationRaw'][0] for r in self.rows if r['classificationMask'][0]]
        self.assertEqual((labels.count(1), labels.count(0)), (24, 13))

    def test_other_mechanisms_are_unknown_not_negative(self):
        other = [r for r in self.rows if r['labelSource'] == 'not-applicable']
        self.assertEqual(len(other), 80)
        self.assertTrue(all(r['regressionRaw'] == [None]*3 and r['classificationRaw'] == [None] for r in other))

    def test_no_landing_keeps_all_masks_false(self):
        c = next(c for c in self.cases if not c['arrival']['registeredLanding'])
        self.assertEqual(self.by[c['candidateId']]['regressionMask'], [False]*3)
        self.assertEqual(self.by[c['candidateId']]['classificationRaw'], [None])

    def test_landed_without_crossing_is_not_height_failure(self):
        selected = [self.by[c['candidateId']] for c in self.cases if c['arrival']['registeredLanding'] and not c['detail']['receiverExitCrossingsAfterLanding']]
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(r['regressionMask'] == [True, True, False] and r['classificationRaw'] == [None] for r in selected))

    def test_failed_routes_can_have_observed_auxiliary_labels(self):
        selected = [self.by[c['candidateId']] for c in self.cases if c['termination'] == 'wrong-order']
        self.assertEqual(len(selected), 13)
        self.assertTrue(all(r['classificationRaw'] == [0] and r['regressionMask'] == [True]*3 for r in selected))

    def test_first_crossing_not_last_or_best(self):
        cases = copy.deepcopy(self.cases)
        c = next(c for c in cases if len(c['detail']['receiverExitCrossingsAfterLanding']) > 1)
        original = self.by[c['candidateId']]
        c['detail']['receiverExitCrossingsAfterLanding'].reverse()
        self.assertEqual(a.target_map(a.extract_targets(self.graphs, cases))[c['candidateId']], original)

    def test_capture_outcome_does_not_choose_crossing(self):
        # Adding a later, seemingly better crossing must not replace the first.
        cases = copy.deepcopy(self.cases)
        c = next(c for c in cases if c['termination'] == 'wrong-order')
        first = c['detail']['receiverExitCrossingsAfterLanding'][0]
        c['detail']['receiverExitCrossingsAfterLanding'].append(dict(first, step=first['step']+100, time=first['time']+1,
            signedHeightError=0., heightPass=True))
        self.assertEqual(a.target_map(a.extract_targets(self.graphs, cases))[c['candidateId']], self.by[c['candidateId']])

    def test_duplicate_case_rejected(self):
        with self.assertRaises(ValueError):
            a.extract_targets(self.graphs, self.cases+[self.cases[0]])

    def test_missing_case_rejected(self):
        with self.assertRaises(ValueError):
            a.extract_targets(self.graphs, self.cases[1:])

    def test_not_run_and_execution_error_rejected(self):
        for status in ('not-run', 'execution-error'):
            cases = copy.deepcopy(self.cases)
            cases[0]['termination'] = status
            with self.assertRaises(ValueError):
                a.extract_targets(self.graphs, cases)

    def test_raw_labels_and_source_flags_unchanged(self):
        self.assertEqual(a.audit.sha(self.graphs), self.raw_hash)
        self.assertTrue(all(r['formalTrainingEligible'] is False and not r['rawMetadataPromoted'] for r in self.rows))

    def test_null_mask_mismatch_rejected(self):
        row = copy.deepcopy(self.rows[0])
        row['regressionRaw'][0] = None
        row['regressionMask'][0] = True
        with self.assertRaises(ValueError):
            a.validate_target(row)

    def test_nonfinite_raw_targets_rejected(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            row = copy.deepcopy(next(r for r in self.rows if r['regressionMask'][0]))
            row['regressionRaw'][0] = value
            with self.assertRaises(ValueError):
                a.validate_target(row)

    def test_nonbinary_classification_rejected(self):
        row = copy.deepcopy(next(r for r in self.rows if r['classificationMask'][0]))
        row['classificationRaw'][0] = .5
        with self.assertRaises(ValueError):
            a.validate_target(row)

    def test_fold_only_fit_and_no_lineage_leakage(self):
        for fold in self.folds:
            normalizer = a.fit_normalizer(self.rows, fold['optimizationCandidateIds'])
            self.assertEqual(normalizer['candidateIds'], fold['optimizationCandidateIds'])
            self.assertFalse(normalizer['heldoutOrValidationUsed'])
            self.assertTrue({self.groups[c] for c in fold['optimizationCandidateIds']}.isdisjoint(
                {self.groups[c] for c in fold['heldoutCandidateIds']}))

    def test_heldout_extreme_labels_do_not_change_fit(self):
        rows = copy.deepcopy(self.rows)
        for r in rows:
            if r['candidateId'] in self.fold['heldoutCandidateIds']:
                r['regressionRaw'] = [1e9 if mask else None for mask in r['regressionMask']]
        self.assertEqual(a.fit_normalizer(rows, self.fold['optimizationCandidateIds']), self.norm)

    def test_batch_target_order_matches_permutation(self):
        t = a.collate_targets(self.rows, self.batch['candidateId'], self.norm)
        self.assertEqual(t['candidateId'], self.batch['candidateId'])
        for i, cid in enumerate(t['candidateId']):
            self.assertEqual(t['regressionMask'][i].tolist(), self.by[cid]['regressionMask'])

    def test_masked_placeholders_are_finite(self):
        t = a.collate_targets(self.rows, self.batch['candidateId'], self.norm)
        self.assertTrue(torch.isfinite(t['regression']).all())
        self.assertTrue((t['regression'][~t['regressionMask']] == 0).all())

    def test_static_projection_discards_all_labels_and_real_ids(self):
        inputs = a.static_input(self.batch)
        self.assertEqual(set(inputs), set(a.STATIC_TENSORS) | {'candidateId'})
        self.assertEqual(inputs['candidateId'], list(range(len(self.batch['candidateId']))))

    def test_label_mutation_cannot_change_static_forward(self):
        altered = copy.deepcopy(self.batch)
        for k in ('regression', 'classification', 'regressionLossMask', 'classificationLossMask'):
            if k in altered:
                altered[k] = torch.zeros_like(altered[k])
        altered['trajectory'] = 'forbidden auxiliary observation'
        altered['candidateId'] = ['anonymous-sensitive-'+str(i) for i in range(len(altered['candidateId']))]
        model = a.ReceiverAuxiliaryGNN(self.registry)
        with torch.no_grad():
            first, second = model(a.static_input(self.batch)), model(a.static_input(altered))
        self.assertTrue(all(torch.equal(first[k], second[k]) for k in first))

    def test_direct_dynamic_input_rejected(self):
        model = a.ReceiverAuxiliaryGNN(self.registry)
        with self.assertRaises(ValueError):
            model(dict(a.static_input(self.batch), regressionMask=torch.ones(1)))

    def test_backbone_outputs_identical_to_original_initial_model(self):
        model = a.ReceiverAuxiliaryGNN(self.registry)
        old = a.grouped.build_model('ordered-gnn', self.registry, a.SPEC['seed'])
        with torch.no_grad():
            actual, expected = model(a.static_input(self.batch)), old(a.static_input(self.batch))
        self.assertTrue(all(torch.equal(actual[k], expected[k]) for k in expected))

    def test_fixed_seed_reproduces_new_heads(self):
        self.assertEqual(a.grouped.state_hash(a.ReceiverAuxiliaryGNN(self.registry)),
                         a.grouped.state_hash(a.ReceiverAuxiliaryGNN(self.registry)))

    def test_forward_head_shapes(self):
        with torch.no_grad():
            out = a.ReceiverAuxiliaryGNN(self.registry)(a.static_input(self.batch))
        self.assertEqual(tuple(out['receiverRegression'].shape), (len(self.batch['candidateId']), 3))
        self.assertEqual(tuple(out['receiverClassification'].shape), (len(self.batch['candidateId']), 1))

    def test_heldout_ids_and_reordered_targets_rejected_in_loss(self):
        targets = a.collate_targets(self.rows, self.batch['candidateId'], self.norm)
        out = a.ReceiverAuxiliaryGNN(self.registry)(a.static_input(self.batch))
        for allowed in (self.fold['heldoutCandidateIds'], self.fold['optimizationCandidateIds'][:-1]):
            with self.assertRaises(ValueError):
                a.auxiliary_loss(out, targets, self.batch['candidateId'], allowed)
        targets['candidateId'] = list(reversed(targets['candidateId']))
        with self.assertRaises(ValueError):
            a.auxiliary_loss(out, targets, self.batch['candidateId'], self.fold['optimizationCandidateIds'])

    def test_masked_loss_matches_manual_formula(self):
        targets = a.collate_targets(self.rows, self.batch['candidateId'], self.norm)
        out = a.ReceiverAuxiliaryGNN(self.registry)(a.static_input(self.batch))
        loss, _ = a.auxiliary_loss(out, targets, self.batch['candidateId'], self.fold['optimizationCandidateIds'])
        expected = out['receiverRegression'].sum()*0
        for j in range(3):
            mask = targets['regressionMask'][:, j]
            expected += ((out['receiverRegression'][mask, j]-targets['regression'][mask, j])**2).mean()
        mask = targets['classificationMask']
        expected += torch.nn.functional.binary_cross_entropy_with_logits(out['receiverClassification'][mask], targets['classification'][mask])
        self.assertTrue(torch.allclose(loss, expected))

    def test_all_missing_auxiliary_targets_zero_loss_not_negative(self):
        rows = copy.deepcopy(self.rows)
        for r in rows:
            r.update(regressionRaw=[None]*3, regressionMask=[False]*3, classificationRaw=[None], classificationMask=[False])
        targets = a.collate_targets(rows, self.batch['candidateId'], self.norm)
        out = a.ReceiverAuxiliaryGNN(self.registry)(a.static_input(self.batch))
        loss, counts = a.auxiliary_loss(out, targets, self.batch['candidateId'], self.fold['optimizationCandidateIds'])
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(counts, dict(regressionValid=[0, 0, 0], classificationValid=0))

    def test_finite_gradients_all_three_folds_without_optimizer_or_save(self):
        with patch.object(torch.optim, 'Adam', side_effect=AssertionError('no optimizer')), \
             patch.object(torch, 'save', side_effect=AssertionError('no weights')):
            for fold in self.folds:
                report, _ = a.smoke(self.graphs, self.pairs, self.registry, self.rows, fold)
                self.assertTrue(report['finiteGradients'] and report['weightsUnchanged'])
                self.assertTrue(report['auxiliarySupervisionReachesBackbone'])
                self.assertEqual(report['optimizerSteps'], 0)

    def test_old_validation_and_sealed_test_read_protected(self):
        with a.grouped.train_source_guard():
            for name in ('validation-new.jsonl', 'test-sealed-new.jsonl', 'test-v4.jsonl'):
                with self.assertRaises(ValueError):
                    Path(name).read_text()

    def test_authority_remains_no_training_no_physics_no_promotion(self):
        for k in ('optimizerSteps', 'newPhysicalRuns', 'formalTrainingEligible', 'testOpened',
                  'automaticWebPromotion', 'trainingAuthorized', 'physicalExecutionAuthorized'):
            self.assertFalse(a.SPEC[k])


if __name__ == '__main__':
    unittest.main(verbosity=2)
