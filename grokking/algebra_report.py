"""Compare algebra analyses across independent seeds and align existing topology.

All joins use exact optimizer steps. No interpolated or carried-forward topology.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .algebra_study import strict_json


def bootstrap_mean(values, *, seed=600, repetitions=2000):
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return dict(n=0, mean=None, standard_deviation=None, mean_ci95=None)
    rng = np.random.default_rng(seed)
    means = np.mean(rng.choice(values, size=(repetitions, len(values)), replace=True), axis=1)
    return dict(n=len(values), mean=float(values.mean()),
                standard_deviation=float(values.std(ddof=1)) if len(values) > 1 else None,
                mean_ci95=np.quantile(means, [.025, .975]).tolist() if len(values) > 1 else None)


def lag_correlations(steps, first, second, *, max_lag=5):
    """Correlations of first differences on a regular exact-step grid.

    Positive lag means second follows first. Missing values invalidate the grid;
    no significance claim, causal interpretation, or optimal-lag selection.
    """
    if len(steps) < 6 or len(set(np.diff(steps))) != 1:
        return dict(status='unavailable: need >=6 regularly spaced common checkpoints', values=[])
    if any(v is None or not np.isfinite(v) for v in [*first, *second]):
        return dict(status='unavailable: missing or nonfinite values', values=[])
    x, y = np.diff(first), np.diff(second)
    values = []
    for lag in range(-max_lag, max_lag + 1):
        xx, yy = (x[:-lag], y[lag:]) if lag > 0 else ((x[-lag:], y[:lag]) if lag < 0 else (x, y))
        if len(xx) < 4 or np.std(xx) == 0 or np.std(yy) == 0:
            continue
        values.append(dict(lag_steps=int(lag * (steps[1] - steps[0])), pairs=len(xx),
                           correlation=float(np.corrcoef(xx, yy)[0, 1])))
    return dict(status='descriptive first-difference correlations', values=values)


def summarize(directories, output_dir, *, topology_dirs=(), seed=600):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('report needs a fresh directory')
    topology = []
    for directory in topology_dirs:
        root = Path(directory)
        metadata = json.loads((root/'analysis.json').read_text())
        topology.append((metadata, json.loads((root/'metrics.json').read_text())))
    grouped, events, aligned, runs, series = {}, [], [], [], []
    seen = set()
    for directory in directories:
        root = Path(directory)
        manifest = json.loads((root/'manifest.json').read_text())
        rows = [json.loads(p.read_text()) for p in sorted(root.glob('algebra_*.json'))]
        # Separate task/configuration; only model seed varies within a seed group.
        config = dict(manifest['config'])
        model_seed = config.pop('seed')
        protocol = {k: manifest[k] for k in ('ridge', 'seed', 'permutations', 'silhouette_samples',
                                            'controls', 'operations', 'functional_tests')}
        protocol['onset_criterion'] = manifest['timing']['criterion']
        protocol['analysis_source_sha256'] = hashlib.sha256(
            json.dumps(manifest['source_files'], sort_keys=True).encode()).hexdigest()
        key = json.dumps(dict(task=manifest['task'], config=config, protocol=protocol), sort_keys=True)
        identity = (key, model_seed)
        if identity in seen:
            raise ValueError('duplicate seed within a task/configuration; avoid pseudoreplication')
        seen.add(identity)
        runs.append(dict(directory=str(root.resolve()), task=manifest['task'], seed=model_seed))
        for layer, result in manifest['timing']['layers'].items():
            for metric, value in result.items():
                grouped.setdefault((key, layer, metric), []).append(value)
        for row in rows:
            for layer, measurement in row['layers'].items():
                observed = (measurement['group']['a']['evaluations'].get('orbit') or {}).get('translation')
                series.append(dict(task=manifest['task'], seed=model_seed, layer=layer, step=row['step'],
                                   separation=measurement['equivalence']['complete']['q'], translation=observed))
                null = [(c['group']['a']['evaluations'].get('orbit') or {}).get('translation')
                        for c in measurement['controls'].values() if 'group' in c]
                null = [v for v in null if v is not None]
                if observed is not None and null:
                    diagnostics = {}
                    for name, candidate in [('observed', measurement), *measurement['controls'].items()]:
                        if 'group' not in candidate:
                            continue
                        group = candidate['group']
                        spectrum = group['a'].get('spectrum', {})
                        orbit = group['a']['evaluations'].get('orbit') or {}
                        diagnostics[name] = dict(translation=orbit.get('translation'), closure=orbit.get('closure'),
                            commutativity=group['commutativity'], complexity=spectrum.get('complexity'),
                            conditioning=spectrum.get('conditioning'),
                            mean_root_distance=float(np.mean(spectrum['root_distances'])) if spectrum.get('root_distances') else None)
                    events.append(dict(run=str(root), step=row['step'], layer=layer,
                        learned_translation=observed, best_control_translation=min(null),
                        diagnostics=diagnostics,
                        beats_every_control=observed < min(null),
                        interpretation='descriptive control comparison, not a p-value'))
        for metadata, topo_rows in topology:
            if metadata['config'] != manifest['config'] or manifest['task'] != 'addition':
                continue
            if set(metadata['checkpoints']) != {r['checkpoint'] for r in rows}:
                continue
            for layer in ('post_block_residual', 'mlp_activation'):
                topo = {r['step']: r for r in topo_rows if r['representation'] == layer
                        and r['geometry'] == 'rms_normalized' and r['valid']}
                selected = [r for r in rows if r['step'] in topo]
                steps = [r['step'] for r in selected]
                q = [r['layers'][layer]['equivalence']['complete']['q'] for r in selected]
                persistence = [topo[r['step']]['h1_total_finite_persistence'] for r in selected]
                spikes, collapses = [], []
                for i in range(1, len(steps)):
                    before, after = persistence[i-1:i+1]
                    if before > 1e-6 and after >= 2 * before:
                        spikes.append(steps[i])
                    if before > 1e-6 and after <= .5 * before:
                        collapses.append(steps[i])
                onset = manifest['timing']['layers'][layer]['translation_onset']
                aligned.append(dict(run=str(root), layer=layer, steps=steps, separation=q,
                    h1_total_finite_persistence=persistence, spike_steps=spikes, collapse_steps=collapses,
                    first_spike_minus_translation=spikes[0]-onset if spikes and onset is not None else None,
                    first_collapse_minus_translation=collapses[0]-onset if collapses and onset is not None else None,
                    lead_lag=lag_correlations(steps, q, persistence)))
    summaries = [dict(group=json.loads(key), layer=layer, metric=metric,
                      observed_seed_count=len(values), absent_count=sum(v is None for v in values),
                      **bootstrap_mean(values, seed=seed)) for (key, layer, metric), values in grouped.items()]
    report = dict(runs=runs, seed_summaries=summaries, control_comparisons=events, topology=aligned,
                  report_source=Path(__file__).read_text(encoding='utf-8'),
                  bootstrap_seed=seed, bootstrap_repetitions=2000,
                  topology_event_rule='successive H1 finite persistence ratio >=2 (spike), <=.5 (collapse), prior >1e-6',
                  limitations=['Intervals condition on observed events; absent events are reported separately.',
                               'One seed cannot provide an across-seed uncertainty interval.',
                               'Exploratory metrics and lag scans have no multiplicity correction.',
                               'Temporal correlation does not establish causation.'])
    strict_json(output/'comparison.json', report)
    lines = [f'Compared {len(runs)} runs.',
             f'{sum(not c["beats_every_control"] for c in events)} / {len(events)} layer-checkpoints fail to beat every activation control.',
             f'{len(aligned)} topology series joined by matching config, checkpoint paths, and exact steps.',
             *report['limitations']]
    (output/'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    plot_comparison(aligned, output, series)
    return report


def plot_comparison(aligned, output, series):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tasks = sorted({r['task'] for r in series})
    if tasks:
        fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 3*len(tasks)), squeeze=False)
        for task, row_axes in zip(tasks, axes):
            selected = [r for r in series if r['task'] == task]
            for ax, metric in zip(row_axes, ('separation', 'translation')):
                for model_seed, layer in sorted({(r['seed'], r['layer']) for r in selected}):
                    values = [r for r in selected if r['seed'] == model_seed and r['layer'] == layer]
                    ax.plot([r['step'] for r in values], [np.nan if r[metric] is None else r[metric] for r in values],
                            label=f'seed {model_seed}, {layer}')
                ax.set(title=f'{task}: {metric}', xlabel='Completed optimizer steps')
                ax.legend(fontsize=5)
        fig.tight_layout()
        fig.savefig(output/'tasks_and_seeds.png')
        plt.close(fig)
    for i, item in enumerate(aligned):
        fig, ax = plt.subplots()
        other = ax.twinx()
        ax.plot(item['steps'], item['separation'], label='Q', color='blue')
        other.plot(item['steps'], item['h1_total_finite_persistence'], label='H1 persistence', color='orange')
        ax.set(xlabel='Completed optimizer steps', ylabel='Separation Q', title=item['layer'])
        other.set_ylabel('H1 total finite persistence (RMS normalized)')
        fig.tight_layout()
        fig.savefig(output/f'topology_aligned_{i}.png')
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analyses', nargs='+', required=True)
    parser.add_argument('--topology-dirs', nargs='*', default=[])
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args(argv)
    summarize(args.analyses, args.output_dir, topology_dirs=args.topology_dirs)


if __name__ == '__main__':
    main()
