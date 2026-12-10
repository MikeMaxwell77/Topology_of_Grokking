"""Offline algebraic analysis of trusted local topology-study checkpoints.

Example: python -m grokking.algebra_study analyze --checkpoints 'outputs/run/checkpoint_*.pt'
    --output-dir outputs/algebra
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .algebra import (activation_controls, equivalence, group_probe, intertwining,
                      probe_split, translation_indices, error)
from .config import TopologyStudyConfig
from .study import StudyTransformer, build_data, load_checkpoint, evaluate, provenance
from .study_analysis import isolated_analysis, behavioral_timing


TASKS = ('addition', 'random_lookup', 'shuffled_labels', 'integer_addition',
         'multiplication', 'legacy_polynomial', 'subtraction', 'modular_power')


def task_labels(inputs, modulus, task, seed):
    """Controls are separate training runs; observational analysis never relabels training."""
    if task not in TASKS:
        raise ValueError('unknown control task')
    a, b = inputs[:, 0], inputs[:, 1]
    labels = (a + b) % modulus
    rng = np.random.default_rng(seed)
    if task == 'random_lookup':
        labels = torch.from_numpy(rng.integers(modulus, size=len(inputs)))
    elif task == 'shuffled_labels':
        labels = labels[torch.from_numpy(rng.permutation(len(inputs)))]
    elif task == 'integer_addition':
        labels = a + b
    elif task == 'multiplication':
        labels = a * b % modulus
    elif task == 'legacy_polynomial':
        labels = (a * b + a + b) % modulus
    elif task == 'subtraction':
        labels = (a - b) % modulus
    elif task == 'modular_power':
        labels = (a.square() + b.square()) % modulus
    return labels


def make_model(config, task):
    model = StudyTransformer(config)
    if task == 'integer_addition':
        model.unembed = torch.nn.Linear(config.d_model, 2 * config.modulus - 1, bias=False)
        torch.nn.init.normal_(model.unembed.weight, std=config.init_std)
    return model


def train_control(config, output_dir, *, task='addition'):
    """Small explicit control runner; historical training/configuration is untouched.

    Full-batch AdamW, no analysis in loop. Saves initialization and fixed cadence.
    No resume support: use the established study trainer for the primary study.
    """
    if task not in TASKS:
        raise ValueError('unknown task')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('control training needs a fresh directory')
    with isolated_analysis(config.analysis_seed):
        torch.manual_seed(config.seed)
        model = make_model(config, task)
        inputs, _, indices = build_data(config)
        labels = task_labels(inputs, config.modulus, task, config.split_seed + 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                     weight_decay=config.weight_decay, betas=(config.beta1, config.beta2),
                                     eps=config.adam_eps, foreach=False)
        history = []
        source = provenance()
        source['source_files']['algebra_study.py'] = Path(__file__).read_text(encoding='utf-8')
        for step in range(config.steps + 1):
            if step:
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(inputs[indices['train']]).double(), labels[indices['train']])
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite control loss')
                loss.backward()
                optimizer.step()
            if step % config.evaluation_interval == 0 or step == config.steps:
                row = dict(step=step)
                for name in ('train', 'heldout'):
                    loss, accuracy = evaluate(model, inputs, labels, indices[name], config.evaluation_batch_size, 'cpu')
                    row.update({f'{name}_loss': loss, f'{name}_accuracy': accuracy})
                history.append(row)
            if step % config.checkpoint_interval == 0 or step == config.steps:
                torch.save(dict(config=asdict(config), task=task, model=model.state_dict(),
                                indices=indices, labels=labels, step=step, history=list(history), source=source),
                           output / f'checkpoint_{step:08d}.pt')
        (output / 'training.json').write_text(json.dumps(history, indent=2))
    return history


def strict_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def task_symmetries(modulus, task):
    """Derive generators independently; no addition claim for product tasks.

    Multiplication: reflect one operand, ab -> -ab. Legacy: (a+1)(b+1)-1,
    reflect shifted operand a -> -a-2, giving y -> -y-2. Both have order 2.
    Other controls retain addition translations as explicitly negative candidates.
    """
    a, b = np.indices((modulus, modulus))
    if task in ('multiplication', 'legacy_polynomial'):
        offset = 0 if task == 'multiplication' else 2
        ta = (((-a - offset) % modulus) * modulus + b).ravel()
        tb = (a * modulus + (-b - offset) % modulus).ravel()
        return dict(a=ta, b=tb), dict(a=2, b=2), ta[tb]
    return dict(a=translation_indices(modulus, 1, 0), b=translation_indices(modulus, 0, 1)), None, None


def measure_cloud(x, labels, indices, modulus, splits, *, seed, ridge, permutations, silhouette_samples,
                  orders=None, invariance_target=None):
    subsets = {name: np.asarray(indices[name]) for name in ('train', 'heldout')}
    subsets['complete'] = np.arange(len(x))
    geometry = {name: equivalence(x[ids], labels[ids], seed=seed, permutations=permutations,
                                 silhouette_samples=silhouette_samples) for name, ids in subsets.items()}
    group, maps = group_probe(x, modulus, splits, ridge=ridge, orders=orders, invariance_target=invariance_target)
    return dict(equivalence=geometry, group=group), maps


def analyze(checkpoints, output_dir, *, seed=600, ridge=1e-3, permutations=19,
            silhouette_samples=256, controls=True, operations=False, functional_tests=False):
    paths = sorted([Path(p) for p in checkpoints], key=lambda p: int(p.stem.split('_')[-1]))
    if not paths or permutations < 0 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('need checkpoints, positive ridge and nonnegative permutations')
    if len({int(p.stem.split('_')[-1]) for p in paths}) != len(paths):
        raise ValueError('duplicate checkpoint steps; analyze each run separately')
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('analysis needs a fresh output directory')
    records, reference = [], None
    with isolated_analysis(seed):
        for path in paths:
            saved = load_checkpoint(path)
            config = TopologyStudyConfig(**saved['config'])
            task = saved.get('task', 'addition')
            identity = (saved['config'], task, saved['source'])
            if reference is None:
                reference, reference_indices = identity, saved['indices']
            if identity != reference or any(not torch.equal(reference_indices[k], saved['indices'][k])
                                           for k in ('train', 'heldout', 'probes')):
                raise ValueError('analyze one run at a time; configuration, source, and splits must match')
            torch.manual_seed(config.seed)
            model = make_model(config, task)
            # Reset gives a fixed initialization control independent of checkpoint order.
            torch.manual_seed(config.seed)
            initial_model = make_model(config, task)
            model.load_state_dict(saved['model'])
            inputs, _, _ = build_data(config)
            labels = saved.get('labels', task_labels(inputs, config.modulus, task, config.split_seed + 1)).numpy()
            targets, orders, invariant = task_symmetries(config.modulus, task)
            splits = probe_split(config.modulus, saved['indices']['train'].numpy(), seed=seed, targets=targets)
            clouds = extract(model, inputs, config.evaluation_batch_size, operations=operations or functional_tests)
            random_clouds = extract(initial_model, inputs, config.evaluation_batch_size,
                                    operations=operations or functional_tests) if controls else {}
            row = dict(step=saved['step'], seed=config.seed, task=task, checkpoint=str(path.resolve()),
                       checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       behavior=next((h for h in saved['history'] if h['step'] == saved['step']), None), layers={})
            maps = {}
            for layer, x in clouds.items():
                measured, maps[layer] = measure_cloud(x, labels, saved['indices'], config.modulus, splits,
                    seed=seed, ridge=ridge, permutations=permutations, silhouette_samples=silhouette_samples,
                    orders=orders, invariance_target=invariant)
                measured['controls'] = {}
                measured['group']['invariance_is_task_symmetry'] = task in ('addition', 'multiplication', 'legacy_polynomial')
                # Independently valid commutativity symmetry for integer and modular
                # arithmetic; NOT asserted for random-table/shuffled-label controls.
                p = config.modulus
                aa, bb = np.indices((p, p))
                swap = (bb * p + aa).ravel()
                heldout_mask = np.zeros(p*p, dtype=bool)
                heldout_mask[saved['indices']['heldout'].numpy()] = True
                swap_ids = np.flatnonzero(heldout_mask & heldout_mask[swap])
                measured['operand_swap_invariance'] = dict(
                    expected_target_symmetry=task in ('addition', 'integer_addition', 'multiplication', 'legacy_polynomial'),
                    heldout_pair_count=len(swap_ids),
                    error=error(x[swap[swap_ids]], x[swap_ids]) if len(swap_ids) else None)
                if controls:
                    candidates = activation_controls(x, seed=seed)
                    candidates['random_initialization'] = random_clouds[layer]
                    for name, candidate in candidates.items():
                        measured['controls'][name], _ = measure_cloud(candidate, labels, saved['indices'], config.modulus,
                            splits, seed=seed, ridge=ridge, permutations=permutations, silhouette_samples=silhouette_samples,
                            orders=orders, invariance_target=invariant)
                    shuffled = np.random.default_rng(seed).permutation(labels)
                    measured['controls']['shuffled_target_labels'] = dict(equivalence={
                        name: equivalence(x[ids], shuffled[ids], permutations=permutations, seed=seed,
                                          silhouette_samples=silhouette_samples)
                        for name, ids in [('train', saved['indices']['train'].numpy()),
                                          ('heldout', saved['indices']['heldout'].numpy()),
                                          ('complete', np.arange(len(x)))]})
                row['layers'][layer] = measured
            row['intertwining'] = {}
            # Real weights only. MLP output is a branch, NOT the post-residual map.
            for source, target, weight in [('mlp_activation', 'mlp_output', model.mlp_out.weight),
                                           ('post_block_residual', 'logits', model.unembed.weight),
                                           ('mlp_input', 'mlp_pre_activation', model.mlp_in.weight),
                                           ('attention_input', 'attention_output', model.attention_out.weight)]:
                if source not in clouds:
                    continue
                for axis in ('a', 'b'):
                    for subset in ('heldout', 'orbit'):
                        ids = splits[axis][subset]
                        value = (intertwining(clouds[source][ids], weight.detach().numpy(),
                                              maps[source][axis], maps[target][axis])
                                 if len(ids) and axis in maps[source] and axis in maps[target] else None)
                        row['intertwining'][f'{source}_to_{target}/{axis}/{subset}'] = value
            if functional_tests:
                secondary = {}
                for axis in ('a', 'b'):
                    ids = splits[axis]['orbit']
                    source, target = 'mlp_pre_activation', 'mlp_activation'
                    secondary[axis] = (error(np.maximum(clouds[source][ids] @ maps[source][axis], 0),
                                             clouds[target][ids] @ maps[target][axis])
                                       if axis in maps[source] and axis in maps[target] else None)
                row['secondary_transformed_activation_relu_test'] = secondary
            records.append(row)
            strict_json(output / f'algebra_{saved["step"]:08d}.json', row)
        manifest = dict(schema_version=1, seed=seed, ridge=ridge, permutations=permutations,
                        silhouette_samples=silhouette_samples, controls=controls, operations=operations,
                        functional_tests=functional_tests,
                        config=saved['config'], task=task,
                        symmetry_interpretation=('input translations are addition symmetries' if task == 'addition'
                            else 'operand reflections of order 2' if task in ('multiplication', 'legacy_polynomial')
                            else 'addition translations are a negative-control candidate, not asserted task symmetries'),
                        splits={a: {k: v.tolist() for k, v in s.items()} for a, s in splits.items()},
                        timing=timing(records, saved['history']),
                        source_files={name: Path(__file__).with_name(name).read_text(encoding='utf-8')
                                      for name in ('algebra.py', 'algebra_study.py')},
                        numpy_version=np.__version__, torch_version=str(torch.__version__))
        strict_json(output / 'manifest.json', manifest)
    plot(records, output)
    return records, manifest


@torch.no_grad()
def extract(model, inputs, batch_size, *, operations=False):
    model.eval()
    batches = {}
    for batch in inputs.split(batch_size):
        captured, handles = {}, []
        if operations:
            def capture(key):
                def hook(module, args, result):
                    captured[key + '_input'] = args[0][:, 2]
                    captured[key + '_output'] = result[:, 2]
                return hook
            handles = [model.mlp_in.register_forward_hook(capture('mlp')),
                       model.attention_out.register_forward_hook(capture('attention'))]
        try:
            values = model.representations(batch)
        finally:
            for handle in handles:
                handle.remove()
        if operations:
            values.update(mlp_input=captured['mlp_input'], mlp_pre_activation=captured['mlp_output'],
                          attention_input=captured['attention_input'], attention_output=captured['attention_output'])
        values['mlp_output'] = model.mlp_out(values['mlp_activation'])
        values['logits'] = model.unembed(values['post_block_residual'])
        for key, value in values.items():
            batches.setdefault(key, []).append(value.numpy())
    return {key: np.concatenate(value).astype(np.float64) for key, value in batches.items()}


def timing(records, history, *, threshold=.1, consecutive=3):
    """Predeclared: a-orbit translation <= .1 for 3 consecutive checkpoints.

    An operational descriptive onset, not a statistical discovery threshold.
    """
    if consecutive < 1 or not 0 <= threshold:
        raise ValueError('invalid onset rule')
    behavior = behavioral_timing(history)
    onsets = {}
    for layer in records[0]['layers']:
        def metric_value(row, metric):
            measured = row['layers'][layer]
            if metric == 'separation':
                value = measured['equivalence']['complete']['q']
                return value is not None and value >= .5
            if metric == 'eigenvalue':
                values = measured['group']['a'].get('spectrum', {}).get('root_distances', [])
                return bool(values) and np.mean(values) <= threshold
            if metric == 'intertwining':
                values = [v for k, v in row['intertwining'].items() if k.startswith(layer + '_to_') and k.endswith('/orbit')]
                return bool(values) and all(v is not None and v <= threshold for v in values)
            value = (measured['group']['a']['evaluations'].get('orbit') or {}).get(metric)
            return value is not None and value <= threshold
        found = {}
        for metric in ('translation', 'closure', 'separation', 'eigenvalue', 'intertwining'):
            found[metric + '_onset'] = next((records[i]['step'] for i in range(len(records)-consecutive+1)
                if all(metric_value(r, metric) for r in records[i:i+consecutive])), None)
        onset = found['translation_onset']
        generalization = behavior['generalization_step']
        onsets[layer] = dict(**found,
                             grokking_minus_translation=(generalization - onset
                                 if generalization is not None and onset is not None else None))
    return dict(criterion=dict(metric='a/orbit', error_threshold=threshold, root_distance_threshold=threshold,
                               separation_threshold=.5, consecutive=consecutive),
                behavior=behavior, layers=onsets,
                interpretation='descriptive; null means not observed; temporal correlation is not causation')


def plot(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = [r['step'] for r in records]
    getters = {
        'separation': lambda m: m['equivalence']['complete']['q'],
        'translation': lambda m: (m['group']['a']['evaluations'].get('orbit') or {}).get('translation'),
        'closure': lambda m: (m['group']['a']['evaluations'].get('orbit') or {}).get('closure'),
        'composition': lambda m: (m['group']['a']['evaluations'].get('orbit') or {}).get('composition', {}).get('2'),
        'commutativity': lambda m: m['group']['commutativity'],
    }
    for name, getter in getters.items():
        fig, ax = plt.subplots()
        for layer in records[0]['layers']:
            values = [getter(r['layers'][layer]) for r in records]
            ax.plot(steps, [np.nan if v is None else v for v in values], label=layer)
        ax.set(xlabel='Completed optimizer steps', ylabel=name)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / f'{name}.png')
        plt.close(fig)
    fig, ax = plt.subplots()
    for key in records[0]['intertwining']:
        ax.plot(steps, [r['intertwining'][key] if r['intertwining'][key] is not None else np.nan for r in records], label=key)
    ax.set(xlabel='Completed optimizer steps', ylabel='Intertwining error')
    ax.legend(fontsize=5)
    fig.tight_layout()
    fig.savefig(output / 'intertwining.png')
    plt.close(fig)
    fig, ax = plt.subplots()
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color='gray', linewidth=.5)
    norm = plt.Normalize(min(steps), max(steps) if max(steps) > min(steps) else min(steps)+1)
    for row in records:
        for layer, values in row['layers'].items():
            eigen = np.asarray(values['group']['a'].get('spectrum', {}).get('eigenvalues', []))
            if len(eigen):
                ax.scatter(eigen[:, 0], eigen[:, 1], s=8, alpha=.5,
                           color=plt.cm.viridis(norm(row['step'])), label=f'{layer}: {row["step"]}')
    ax.set(xlabel='Real', ylabel='Imaginary', aspect='equal')
    if len(records) <= 5:
        ax.legend(fontsize=5)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='viridis'), ax=ax, label='Completed optimizer steps')
    fig.tight_layout()
    fig.savefig(output / 'eigenvalues.png')
    plt.close(fig)
    fig, ax = plt.subplots()
    for layer in records[0]['layers']:
        ax.plot(steps, [r['layers'][layer]['equivalence']['complete']['q'] for r in records], label=layer + ' Q')
    for name in ('train', 'heldout'):
        ax.plot(steps, [(r['behavior'] or {}).get(name + '_accuracy', np.nan) for r in records], '--', label=name + ' accuracy')
    ax.set(xlabel='Completed optimizer steps', ylabel='Separation / accuracy')
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(output / 'accuracy_aligned.png')
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    analysis = sub.add_parser('analyze')
    analysis.add_argument('--checkpoints', nargs='+', required=True)
    analysis.add_argument('--output-dir', type=Path, required=True)
    analysis.add_argument('--ridge', type=float, default=1e-3)
    analysis.add_argument('--permutations', type=int, default=19)
    analysis.add_argument('--silhouette-samples', type=int, default=256)
    analysis.add_argument('--seed', type=int, default=600)
    analysis.add_argument('--no-controls', action='store_true')
    analysis.add_argument('--operations', action='store_true', help='also capture MLP input and attention projection operations')
    analysis.add_argument('--functional-tests', action='store_true', help='separate secondary ReLU test with transformed activations')
    train = sub.add_parser('train-control')
    train.add_argument('--task', choices=TASKS, required=True)
    train.add_argument('--output-dir', type=Path, required=True)
    train.add_argument('--modulus', type=int, default=5)
    train.add_argument('--steps', type=int, default=4)
    train.add_argument('--seed', type=int, default=42)
    diagnostic_parser = sub.add_parser('diagnostic', help='tiny two-seed primary and five-task control diagnostic')
    diagnostic_parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == 'analyze':
        paths = sorted(set(p for pattern in args.checkpoints for p in glob.glob(pattern)))
        analyze(paths, args.output_dir, seed=args.seed, ridge=args.ridge, permutations=args.permutations,
                silhouette_samples=args.silhouette_samples, controls=not args.no_controls,
                operations=args.operations, functional_tests=args.functional_tests)
    elif args.command == 'train-control':
        config = TopologyStudyConfig(modulus=args.modulus, steps=args.steps, seed=args.seed,
            d_model=8, n_heads=2, d_ff=16, probe_size=min(16, args.modulus ** 2),
            checkpoint_interval=2, evaluation_interval=2, train_fraction=.6)
        train_control(config, args.output_dir, task=args.task)
    else:
        diagnostic(args.output_dir)


def diagnostic(output_dir):
    """End-to-end wiring diagnostic, deliberately far too short to claim grokking."""
    from dataclasses import replace
    from .study import run
    from .study_analysis import analyze as analyze_topology
    from .algebra_report import summarize
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('diagnostic needs a fresh directory')
    config = TopologyStudyConfig(modulus=7, d_model=8, n_heads=2, d_ff=12, steps=4,
        checkpoint_interval=2, evaluation_interval=2, probe_size=16, train_fraction=.65)
    directories, topology = [], []
    for model_seed in (42, 43):
        current = replace(config, seed=model_seed)
        root = output / f'addition_seed{model_seed}'
        run(current, root/'train')
        paths = sorted((root/'train').glob('checkpoint_*.pt'))
        analyze(paths, root/'algebra', permutations=3, silhouette_samples=32)
        analyze_topology(paths, root/'topology')
        directories.append(root/'algebra')
        topology.append(root/'topology')
    for task in TASKS[1:]:
        root = output/task
        train_control(replace(config, steps=2), root/'train', task=task)
        analyze(sorted((root/'train').glob('checkpoint_*.pt')), root/'algebra',
                permutations=3, silhouette_samples=32)
        directories.append(root/'algebra')
    result = summarize(directories, output/'report', topology_dirs=topology)
    print((output/'report/report.txt').read_text(), flush=True)
    return result


if __name__ == '__main__':
    main()
