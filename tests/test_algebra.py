import json
from pathlib import Path
import uuid
import unittest

import numpy as np
import torch

from grokking.algebra import (activation_controls, effective_rank, equivalence, error,
    fit_translation, group_probe, intertwining, probe_split, spectrum, translation_indices)
from grokking.algebra_study import analyze, task_labels, task_symmetries, train_control
from grokking.config import TopologyStudyConfig
from grokking.algebra_report import bootstrap_mean, lag_correlations, summarize


class AlgebraTests(unittest.TestCase):
    def test_pair_averages_match_explicit_distinct_pairs(self):
        x = np.array([[0., 1], [2, 1], [3, 4], [5, 1], [8, 3]])
        labels = np.array([0, 0, 1, 1, 1])
        result = equivalence(x, labels, permutations=9)
        within, between = [], []
        for i in range(len(x)):
            for j in range(len(x)):
                if i != j:
                    (within if labels[i] == labels[j] else between).append(np.square(x[i] - x[j]).sum())
        self.assertAlmostEqual(result['within_distance'], np.mean(within))
        self.assertAlmostEqual(result['between_distance'], np.mean(between))
        self.assertAlmostEqual(result['within_variance'] + result['between_variance'], np.square(x - x.mean(0)).sum() / len(x))
        self.assertEqual(result['within_ordered_pairs'], 8)
        self.assertEqual(len(result['null_q']), 9)
        self.assertEqual(result, equivalence(x, labels, permutations=9))

    def test_collapsed_singleton_and_one_class(self):
        result = equivalence(np.zeros((9, 4)), np.arange(9) % 3, permutations=3)
        self.assertIsNone(result['q'])
        self.assertEqual(result['centroid_effective_rank'], 0.)
        self.assertEqual(result['silhouette'], 0.)
        self.assertIsNone(error(np.zeros((3, 2)), np.zeros((3, 2))))
        self.assertIsNone(equivalence(np.eye(3), [0, 1, 2])['within_distance'])
        self.assertIsNone(equivalence(np.eye(3), [0, 0, 0])['between_distance'])
        self.assertEqual(spectrum(np.eye(4), np.zeros((9, 4)), 3)['supported_rank'], 0)
        with self.assertRaises(ValueError):
            equivalence([[np.nan]], [0])

    def test_exact_cyclic_and_rotation(self):
        for x in (np.eye(5), np.column_stack((np.cos(np.arange(5)*2*np.pi/5), np.sin(np.arange(5)*2*np.pi/5)))):
            y = np.roll(x, -1, axis=0)
            a = fit_translation(x, y, ridge=1e-12)
            self.assertLess(error(x @ a, y), 1e-18)
            self.assertLess(error(x @ np.linalg.matrix_power(a, 5), x), 1e-18)
            self.assertLess(max(spectrum(a, x, 5)['root_distances']), 1e-9)
            padded = np.column_stack((x, np.zeros((len(x), 7))))
            ap = fit_translation(padded, np.roll(padded, -1, axis=0), ridge=1e-12)
            self.assertEqual(spectrum(ap, padded, 5)['supported_rank'], x.shape[1])

    def test_random_full_rank_can_fake_closure_without_generalization(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(5, 5))
        target = np.roll(x, -1, axis=0)
        a = fit_translation(x, target, ridge=1e-14)
        self.assertLess(error(x @ np.linalg.matrix_power(a, 5), x), 1e-12)
        unseen = rng.normal(size=(20, 5))
        self.assertGreater(error(unseen @ a, rng.normal(size=(20, 5))), .5)

    def test_low_rank_and_irrelevant_dimensions(self):
        rng = np.random.default_rng(6)
        low = rng.normal(size=(40, 2)) @ rng.normal(size=(2, 9))
        a = fit_translation(low, np.roll(low, -1, axis=0))
        self.assertEqual(spectrum(a, low, 5)['supported_rank'], 2)
        self.assertTrue(np.isfinite(a).all())
        angle = np.arange(5) * 2 * np.pi / 5
        signal = np.column_stack((np.cos(angle), np.sin(angle)))
        x = np.tile(signal, (10, 1))
        noisy = np.column_stack((x, rng.normal(size=(50, 8))))
        target = np.column_stack((np.roll(x, -1, axis=0), rng.normal(size=(50, 8))))
        a = fit_translation(noisy[:25], target[:25])
        self.assertGreater(error(noisy[25:] @ a, target[25:]), .1)

    def test_supported_intertwining(self):
        x = np.eye(2)
        a = np.array([[0., -1.], [1., 0.]])
        w = np.diag([2., 3.])
        b = np.linalg.inv(w.T) @ a @ w.T
        self.assertLess(intertwining(x, w, a, b), 1e-25)
        self.assertGreater(intertwining(x, w, a, np.eye(2)), .1)

    def test_split_disjoint_endpoints_orbits_and_exact_sum(self):
        p = 11
        rng = np.random.default_rng(7)
        training = rng.permutation(p*p)[:int(.65*p*p)]
        splits = probe_split(p, training)
        fit_endpoints = set()
        for s in splits.values():
            fit_endpoints.update(s['fit'])
            fit_endpoints.update(s['target'][s['fit']])
        for s in splits.values():
            for key in ('heldout', 'orbit'):
                self.assertFalse(fit_endpoints.intersection(s[key]))
                self.assertFalse(fit_endpoints.intersection(s['target'][s[key]]))
        aa, bb = np.indices((p,p))
        angle = ((aa+bb).ravel() % p)*2*np.pi/p
        x = np.column_stack((np.cos(angle), np.sin(angle)))
        result, _ = group_probe(x, p, splits, ridge=1e-12)
        for axis in ('a', 'b'):
            self.assertLess(result[axis]['evaluations']['orbit']['translation'], 1e-20)
            self.assertLess(result[axis]['evaluations']['orbit']['composition']['3'], 1e-18)
        self.assertLess(result['commutativity'], 1e-20)
        self.assertLess(result['target_preserving_invariance'], 1e-20)

    def test_controls_and_task_symmetries(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(5000, 3)) @ np.diag([5, 1, .01]) + 2
        controls = activation_controls(x)
        np.testing.assert_allclose(np.cov(controls['covariance_matched'].T), np.cov(x.T), rtol=.2, atol=.05)
        self.assertEqual(sorted(map(tuple, x)), sorted(map(tuple, controls['shuffled_assignment'])))
        p = 5
        aa, bb = np.indices((p,p))
        inputs = torch.tensor(np.column_stack((aa.ravel(),bb.ravel(),np.full(p*p,p))))
        for task in ('multiplication', 'legacy_polynomial'):
            targets, orders, invariant = task_symmetries(p, task)
            labels = task_labels(inputs, p, task, 0).numpy()
            np.testing.assert_array_equal(labels[invariant], labels)
            for axis in ('a','b'):
                np.testing.assert_array_equal(targets[axis][targets[axis]], np.arange(p*p))
                transformed = -labels if task == 'multiplication' else -labels-2
                np.testing.assert_array_equal(labels[targets[axis]], transformed % p)

    def test_small_checkpoint_analysis_is_observational(self):
        torch.set_num_threads(1)
        config = TopologyStudyConfig(modulus=5, d_model=8, n_heads=2, d_ff=12,
            steps=2, checkpoint_interval=1, evaluation_interval=1, probe_size=9, train_fraction=.7)
        root = Path('outputs') / ('algebra_test_' + uuid.uuid4().hex)
        with self.subTest('checkpoint analysis'):
            train_control(config, root/'train')
            paths = sorted((root/'train').glob('checkpoint_*.pt'))
            originals = [p.read_bytes() for p in paths]
            before = torch.get_rng_state().clone()
            rows, manifest = analyze(paths, root/'analysis', permutations=2, silhouette_samples=16,
                                     functional_tests=True)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(originals, [p.read_bytes() for p in paths])
            self.assertEqual(len(rows), 3)
            self.assertIn('random_initialization', rows[0]['layers']['logits']['controls'])
            self.assertTrue((root/'analysis/eigenvalues.png').exists())
            json.loads((root/'analysis/manifest.json').read_text())
            self.assertEqual(manifest['ridge'], 1e-3)
            self.assertIn('secondary_transformed_activation_relu_test', rows[0])
            report = summarize([root/'analysis'], root/'report')
            self.assertEqual(report['seed_summaries'][0]['observed_seed_count'], 1)
            with self.assertRaises(ValueError):
                analyze(paths, root/'analysis')

    def test_uncertainty_and_lag(self):
        self.assertIsNone(bootstrap_mean([1])['mean_ci95'])
        self.assertEqual(bootstrap_mean([1,2,3])['mean'], 2)
        self.assertEqual(bootstrap_mean([None])['n'], 0)
        rng = np.random.default_rng(23)
        increments = rng.normal(size=29)
        x = np.r_[0, np.cumsum(increments)]
        y = np.r_[0, 0, np.cumsum(increments[:-1])]
        lag = lag_correlations(list(range(30)), x, y)
        peak = max(lag['values'], key=lambda r: r['correlation'])
        self.assertEqual(peak['lag_steps'], 1)
        self.assertAlmostEqual(peak['correlation'], 1.)


if __name__ == '__main__':
    unittest.main()
