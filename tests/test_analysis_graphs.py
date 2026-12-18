import csv
import json
from pathlib import Path
import unittest
import uuid

import numpy as np

from grokking.analysis_graphs import covariance_spectrum, generate, step_edges


class AnalysisGraphTests(unittest.TestCase):
    def test_spacing_and_rank(self):
        np.testing.assert_allclose(step_edges([0, 10, 40]), [-5, 5, 25, 55])
        with self.assertRaises(ValueError):
            step_edges([1, 1])
        values, rank = covariance_spectrum([[-1, 0], [1, 0], [0, -1], [0, 1]])
        np.testing.assert_allclose(values, [.5, .5])
        self.assertAlmostEqual(rank, 2)
        self.assertTrue(np.isnan(covariance_spectrum(np.ones((3, 2)))[1]))

    def test_saved_exports_generate_all_six_graphs(self):
        root = Path('outputs') / ('analysis_graphs_test_' + uuid.uuid4().hex)
        topology, fourier, interventions = [root / name for name in ('topology', 'fourier', 'interventions')]
        for directory in (topology, fourier, interventions):
            directory.mkdir(parents=True)
        timing = {'memorization_step': 0, 'generalization_step': 40}
        (topology / 'analysis.json').write_text(json.dumps({'timing': timing}))
        (fourier / 'manifest.json').write_text(json.dumps({'behavior': timing}))
        history, metrics, results = [], [], []
        for step in (0, 10, 40):
            history.append(dict(step=step, train_accuracy=1., heldout_accuracy=.8,
                                train_loss=.1, heldout_loss=.3))
            for mode in ('raw', 'rms_normalized'):
                metrics.append(dict(step=step, representation='post_block_residual', geometry=mode,
                                    valid=step != 10, representation_rms=2., h1_total_finite_persistence=.5))
            if step != 10:
                np.savez(topology / f'topology_post_block_residual_rms_normalized_{step:08d}.npz',
                         scales=[0., 1., 2.], betti_h1=[0, 1, 0])
            np.savez(topology / f'representations_{step:08d}.npz', step=step, probe_indices=[1, 2, 3],
                     post_block_residual=[[1., 0.], [0., 1.], [-1., 0.]])
            np.savez(fourier / f'spectra_{step:08d}.npz',
                     post_block_residual_pair_ids=[[0, 0], [1, 1], [1, 2]],
                     post_block_residual_pair_energy=[10., 3., 1.])
            (fourier / f'fourier_{step:08d}.json').write_text(json.dumps({'behavior': history[-1]}))
            for strength in (0., .5, 1.):
                for kind in ('targeted', 'random', 'rotated'):
                    results.append(dict(checkpoint=f'checkpoint_{step}', step=step, split='heldout',
                                        strength=strength, condition=kind, accuracy=1. - strength / 2,
                                        loss=.1 + strength))
        (topology / 'metrics.json').write_text(json.dumps(metrics))
        with (topology / 'training.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        (interventions / 'results.json').write_text(json.dumps(results))
        output = root / 'plots'
        manifest = generate(output, topology_dir=topology, fourier_dir=fourier,
                            intervention_dir=interventions)
        self.assertEqual(set(manifest['graphs'].values()), {'generated'})
        self.assertEqual(len(list(output.glob('*.png'))), 8)
        for path in output.glob('*.png'):
            self.assertGreater(path.stat().st_size, 1000)
        with self.assertRaisesRegex(ValueError, 'fresh'):
            generate(output, topology_dir=topology)
        missing = generate(root / 'partial', intervention_dir=interventions)
        self.assertEqual(missing['graphs']['1'], 'missing input')


if __name__ == '__main__':
    unittest.main()
