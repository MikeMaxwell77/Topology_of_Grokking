"""Six diagnostic graphs from saved offline analyses; no training required."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_json(path):
    return Path(path).read_text(encoding='utf-8')


def step_edges(steps):
    """Cell edges preserving irregular checkpoint spacing."""
    steps = np.asarray(steps, dtype=float)
    if not len(steps) or np.any(np.diff(steps) <= 0):
        raise ValueError('steps must be nonempty, unique and increasing')
    if len(steps) == 1:
        return np.array([steps[0] - .5, steps[0] + .5])
    return np.r_[steps[0] - (steps[1] - steps[0]) / 2,
                 (steps[:-1] + steps[1:]) / 2,
                 steps[-1] + (steps[-1] - steps[-2]) / 2]


def covariance_spectrum(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('spectrum requires at least two finite representation vectors')
    eigenvalues = np.linalg.svd(points - points.mean(0), compute_uv=False) ** 2 / len(points)
    if eigenvalues.sum() == 0:
        return eigenvalues, np.nan
    weights = eigenvalues[eigenvalues > 0] / eigenvalues.sum()
    return eigenvalues, float(np.exp(-np.sum(weights * np.log(weights))))


def finish(fig, output, name, timing=None):
    for ax in fig.axes:
        if ax.get_xlabel() == 'Optimizer step':
            for key, label, color in [('memorization_step', 'Memorization', 'tab:orange'),
                                      ('generalization_step', 'Generalization', 'tab:green')]:
                value = (timing or {}).get(key)
                if value is not None:
                    ax.axvline(value, color=color, linestyle='--', label=label)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / name, dpi=160)
    plt.close(fig)


def learning(history, output, timing):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for split in ('train', 'heldout'):
        for ax, metric in zip(axes, ('accuracy', 'loss')):
            ax.plot([r['step'] for r in history], [r[f'{split}_{metric}'] for r in history], label=split)
            ax.set(xlabel='Optimizer step', ylabel=metric.capitalize())
    axes[0].set_ylim(0, 1.02)
    finish(fig, output, '01_learning_curves.png', timing)


def topology_scale(rows, history, representation, output, timing):
    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    for ax, mode in zip(axes, ('raw', 'rms_normalized')):
        selected = sorted((r for r in rows if r['representation'] == representation and r['geometry'] == mode),
                          key=lambda r: r['step'])
        ax.plot([r['step'] for r in selected],
                [r.get('h1_total_finite_persistence', np.nan) if r['valid'] else np.nan for r in selected])
        ax.set_ylabel(f'{mode}\nH1 persistence')
    selected = sorted((r for r in rows if r['representation'] == representation and r['geometry'] == 'raw'),
                      key=lambda r: r['step'])
    axes[2].plot([r['step'] for r in selected], [r['representation_rms'] for r in selected])
    axes[2].set_ylabel('Representation RMS')
    axes[3].plot([r['step'] for r in history], [r['heldout_accuracy'] for r in history])
    axes[3].set_ylabel('Held-out accuracy')
    for ax in axes:
        ax.set_xlabel('Optimizer step')
    fig.suptitle(representation)
    finish(fig, output, '02_topology_and_scale.png', timing)


def betti_heatmap(root, rows, representation, output, timing):
    selected = sorted((r for r in rows if r['representation'] == representation and
                       r['geometry'] == 'rms_normalized'), key=lambda r: r['step'])
    if not selected:
        return False
    scales, curves = None, []
    for row in selected:
        if not row['valid']:
            curves.append(None)
            continue
        with np.load(root / f'topology_{representation}_rms_normalized_{row["step"]:08d}.npz') as data:
            current = data['scales']
            if scales is not None and not np.array_equal(scales, current):
                raise ValueError('Betti heatmap requires identical filtration scales')
            scales = current.copy()
            curves.append(data['betti_h1'].copy())
    if scales is None:
        return False
    matrix = np.array([np.full(len(scales), np.nan) if c is None else c for c in curves])
    fig, ax = plt.subplots(figsize=(11, 5))
    mesh = ax.pcolormesh(step_edges([r['step'] for r in selected]), step_edges(scales), matrix.T,
                         shading='flat', vmin=0, cmap='viridis')
    fig.colorbar(mesh, ax=ax, label='Living H1 loops (missing measurements blank)')
    ax.set(xlabel='Optimizer step', ylabel='RMS-normalized filtration scale', title=representation)
    finish(fig, output, '03_betti_heatmap.png', timing)
    return True


def representation_spectrum(root, representation, output, timing):
    paths = sorted(root.glob('representations_*.npz'))
    if not paths:
        return False
    steps, ranks, spectra, reference = [], [], [], None
    for path in paths:
        with np.load(path) as data:
            probes = data['probe_indices']
            if reference is not None and not np.array_equal(reference, probes):
                raise ValueError('representation probes differ across checkpoints')
            reference = probes.copy()
            values, rank = covariance_spectrum(data[representation])
            steps.append(int(data['step']))
            ranks.append(rank)
            spectra.append(values)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # Deterministic temporal snapshots, not selected by a geometry peak.
    for index in sorted({0, len(steps) // 2, len(steps) - 1}):
        axes[0].plot(np.arange(1, len(spectra[index]) + 1), spectra[index], label=f'Step {steps[index]}')
    axes[0].set(xlabel='Eigenvalue rank', ylabel='Covariance eigenvalue', yscale='symlog',
                title='First / middle / last checkpoint')
    axes[1].plot(steps, ranks)
    axes[1].set(xlabel='Optimizer step', ylabel='Covariance effective rank')
    finish(fig, output, '04_representation_spectrum.png', timing)
    return True


def fourier_heatmap(root, representation, output):
    paths = sorted(root.glob('spectra_*.npz'))
    if not paths:
        return False
    ids, energies, steps, accuracies = None, [], [], []
    for path in paths:
        step = int(path.stem.split('_')[-1])
        with np.load(path) as data:
            current = data[f'{representation}_pair_ids']
            if ids is not None and not np.array_equal(ids, current):
                raise ValueError('Fourier orbit identities differ across checkpoints')
            ids = current.copy()
            mass = data[f'{representation}_pair_energy'][1:].copy()  # exclude DC
            energies.append(mass / mass.sum() if mass.sum() > 0 else np.full_like(mass, np.nan))
        record = json.loads(read_json(root / f'fourier_{step:08d}.json'))
        steps.append(step)
        accuracies.append((record.get('behavior') or {}).get('heldout_accuracy', np.nan))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    mesh = axes[0].pcolormesh(step_edges(steps), np.arange(len(ids)), np.asarray(energies).T,
                             shading='flat', vmin=0, vmax=1)
    fig.colorbar(mesh, cax=axes[0].inset_axes([1.02, 0, .02, 1]), label='Fraction of non-DC energy')
    axes[0].set_ylabel('Canonical conjugate orbit index')
    axes[0].set_title(representation + ' (fixed orbit order; identities in CSV)')
    axes[1].plot(steps, accuracies)
    axes[1].set(ylabel='Held-out accuracy', ylim=(0, 1.02))
    for ax in axes:
        ax.set_xlabel('Optimizer step')
    timing = json.loads(read_json(root / 'manifest.json'))['behavior']
    finish(fig, output, '05_fourier_heatmap.png', timing)
    with (output / '05_fourier_orbits.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['orbit_index', 'frequency_coordinates'])
        writer.writerows((i, json.dumps(v.tolist())) for i, v in enumerate(ids[1:]))
    return True


def dose_response(root, output, split='heldout'):
    rows = [r for r in json.loads(read_json(root / 'results.json')) if r['split'] == split]
    if not rows:
        return False
    # Each checkpoint gets its own panel pair; never pool model ages or control draws.
    checkpoints = sorted({r['checkpoint'] for r in rows}, key=str)
    for index, checkpoint in enumerate(checkpoints):
        group = [r for r in rows if r['checkpoint'] == checkpoint]
        baseline = next(r for r in group if r['strength'] == 0)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, metric in zip(axes, ('accuracy', 'loss')):
            ax.axhline(baseline[metric], label='Clean', color='black', linestyle='--')
            for kind in ('targeted', 'random', 'rotated'):
                selected = [r for r in group if r['condition'] == kind and r['strength'] != 0]
                strengths = sorted({r['strength'] for r in selected})
                values = [[r[metric] for r in selected if r['strength'] == s] for s in strengths]
                means = [np.mean(v) for v in values]
                ax.plot(strengths, means, marker='o', label=kind)
                if kind != 'targeted' and strengths:
                    ax.fill_between(strengths, [min(v) for v in values], [max(v) for v in values], alpha=.15)
            ax.set(xlabel='Intervention strength', ylabel=metric.capitalize())
        axes[0].set_ylim(0, 1.02)
        fig.suptitle(f'{split} · step {baseline["step"]} · control shading = draw range')
        finish(fig, output, f'06_dose_response_{index:03d}.png')
    return True


def generate(output_dir, *, topology_dir=None, fourier_dir=None, intervention_dir=None,
             representation='post_block_residual', split='heldout'):
    if not any((topology_dir, fourier_dir, intervention_dir)):
        raise ValueError('provide at least one analysis input directory')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('use a fresh output directory')
    status = {str(i): 'missing input' for i in range(1, 7)}
    if topology_dir:
        root = Path(topology_dir)
        rows = json.loads(read_json(root / 'metrics.json'))
        metadata = json.loads(read_json(root / 'analysis.json'))
        with (root / 'training.csv').open(newline='', encoding='utf-8') as stream:
            history = [{k: float(v) for k, v in r.items() if v} for r in csv.DictReader(stream)]
        if not history or not any(r['representation'] == representation for r in rows):
            raise ValueError('missing training history or requested representation')
        timing = metadata['timing']
        learning(history, output, timing)
        topology_scale(rows, history, representation, output, timing)
        status.update({'1': 'generated', '2': 'generated'})
        status['3'] = 'generated' if betti_heatmap(root, rows, representation, output, timing) else 'no valid topology'
        status['4'] = 'generated' if representation_spectrum(root, representation, output, timing) else 'no representations'
    if fourier_dir:
        status['5'] = 'generated' if fourier_heatmap(Path(fourier_dir), representation, output) else 'no spectra'
    if intervention_dir:
        status['6'] = 'generated' if dose_response(Path(intervention_dir), output, split) else 'no matching split'
    manifest = dict(graphs=status, representation=representation, split=split,
                    inputs={k: str(Path(v).resolve()) if v else None for k, v in
                            [('topology', topology_dir), ('fourier', fourier_dir), ('intervention', intervention_dir)]},
                    note='Inputs are plotted separately; supplying directories does not establish run identity. '
                         'Aligned changes do not establish causation. Control draws are not training seeds.')
    (output / 'graphs.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topology-dir', type=Path)
    parser.add_argument('--fourier-dir', type=Path)
    parser.add_argument('--intervention-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--representation', default='post_block_residual',
                        choices=('post_block_residual', 'mlp_activation'))
    parser.add_argument('--split', choices=('train', 'heldout'), default='heldout')
    args = parser.parse_args(argv)
    print(json.dumps(generate(**vars(args)), indent=2))


if __name__ == '__main__':
    main()
