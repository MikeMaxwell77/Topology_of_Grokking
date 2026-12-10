"""Optional offline temporal Fourier analysis of trusted study checkpoints."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import fourier as f
from .algebra import activation_controls
from .algebra_study import extract, make_model
from .config import TopologyStudyConfig
from .study import build_data, load_checkpoint
from .study_analysis import isolated_analysis, behavioral_timing


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def estimate(config):
    p = config.modulus
    return dict(logit_real_bytes=8*p**3,
                working_bytes_estimate=128*p**3 + 128*p*p*(config.d_ff+config.d_model),
                note='Conservative array estimate, not a bound on FFT/backend workspace; extraction is batched.')


def analyze(paths, output_dir, *, logits=False, controls=False, reconstructions=False,
            memory_mib=2048, seed=600, maxdim=1, fixed_frequencies=None):
    paths = sorted(map(Path, paths), key=lambda p: int(p.stem.split('_')[-1]))
    if not paths:
        raise ValueError('no checkpoints matched')
    if maxdim not in (1,2):
        raise ValueError('maxdim must be 1 or 2')
    fixed = json.loads(Path(fixed_frequencies).read_text()) if fixed_frequencies else {}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('use a fresh analysis directory')
    records, previous, identity, steps = [], {}, None, set()
    with isolated_analysis(seed):
        for path in paths:
            saved = load_checkpoint(path)
            config = TopologyStudyConfig(**saved['config'])
            task = saved.get('task', 'addition')
            signature = (saved['config'], task, saved['source'])
            if identity is None:
                identity, indices = signature, saved['indices']
            if signature != identity or any(not torch.equal(indices[k], saved['indices'][k])
                                           for k in ('train', 'heldout', 'probes')):
                raise ValueError('analyze each run separately with identical splits/source')
            step = saved['step']
            if step in steps:
                raise ValueError('duplicate checkpoint step')
            steps.add(step)
            costs = estimate(config)
            if costs['working_bytes_estimate'] > memory_mib * 2**20:
                raise ValueError(f'estimated working arrays exceed memory budget: {costs}')
            torch.manual_seed(config.seed)
            model = make_model(config, task)
            model.load_state_dict(saved['model'])
            inputs, _, _ = build_data(config)
            clouds = extract(model, inputs, config.evaluation_batch_size)
            p = config.modulus
            signals = {'embedding': (model.embedding.weight[:p].detach().double(), 1)}
            for name, cloud in clouds.items():
                if name == 'logits':
                    if not logits:
                        continue
                    if cloud.shape[1] != p:
                        # Integer addition has 2p-1 classes: no cyclic candidate-answer axis.
                        continue
                    tensor = torch.from_numpy(cloud.reshape(p,p,p))
                    signals['logits_raw'] = (tensor, 3)
                    signals['logits_centered'] = (tensor-tensor.mean(2, keepdim=True), 3)
                else:
                    signals[name] = (torch.from_numpy(cloud.reshape(p,p,-1)), 2)
            row = dict(step=step, task=task, seed=config.seed,
                       checkpoint=str(path.resolve()),
                       checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                       behavior=next((r for r in saved['history'] if r['step']==step), None), layers={})
            arrays = {}
            for name, (signal, dimensions) in signals.items():
                coeff = f.transform(signal, dimensions)
                measured, power, ids, masses = f.measure(coeff, dimensions)
                arrays[name+'_power'] = power
                arrays[name+'_normalized_power'] = power/power.sum() if power.sum()>0 else np.full_like(power,np.nan)
                arrays[name+'_pair_ids'] = np.asarray(ids)
                arrays[name+'_pair_energy'] = masses
                measured['active_pairs'] = [list(index) for index,mass in zip(ids[1:],masses[1:])
                                            if masses[1:].sum()>0 and mass/masses[1:].sum()>=.01]
                arrays[name+'_pair_rank'] = np.argsort(np.argsort(-masses,kind='stable'),kind='stable')
                if name in fixed:
                    selected = {tuple(index) for index in fixed[name]}
                    if not selected.issubset(set(ids)-{ids[0]}):
                        raise ValueError('fixed frequencies must be eligible canonical conjugate-orbit IDs')
                    selected_energy = sum(masses[i] for i,index in enumerate(ids) if index in selected)
                    measured['fixed_concentration'] = float(selected_energy/masses[1:].sum()) if masses[1:].sum()>0 else None
                measured['temporal'] = None
                if name in previous:
                    old, oldstep, oldmetrics, olddt = previous[name]
                    metrics, growth, velocity = f.temporal(coeff, old, step-oldstep, dimensions,
                        olddt, oldmetrics['velocity'] if oldmetrics else None)
                    old_ids = f.measure(old, dimensions)[0]['dominant']
                    metrics['top5_overlap'] = len(set(map(tuple,old_ids)) & set(map(tuple,measured['dominant']))) / max(1,len(measured['dominant']))
                    old_measured=f.measure(old,dimensions)
                    old_masses=old_measured[3]
                    old_active={index for index,mass in zip(old_measured[2][1:],old_masses[1:])
                                if old_masses[1:].sum()>0 and mass/old_masses[1:].sum()>=.01}
                    active=set(map(tuple,measured['active_pairs']))
                    metrics['appeared_pairs'] = [list(i) for i in sorted(active-old_active)]
                    metrics['disappeared_pairs'] = [list(i) for i in sorted(old_active-active)]
                    arrays[name+'_energy_growth'] = growth
                    arrays[name+'_frequency_velocity'] = velocity
                    measured['temporal'] = metrics
                previous[name] = (coeff, step, measured['temporal'],
                                  measured['temporal']['spacing'] if measured['temporal'] else None)
                if controls and dimensions == 2:
                    candidates = activation_controls(signal.reshape(p*p,-1).numpy(), seed=seed)
                    order = np.random.default_rng(seed).permutation(p)
                    candidates['shuffled_token_order'] = signal[order][:,order].reshape(p*p,-1).numpy()
                    measured['controls'] = {key:f.measure(f.transform(value.reshape(p,p,-1),2),2)[0]
                                            for key,value in candidates.items()}
                if reconstructions and dimensions == 2:
                    masks = f.regions(power.shape)
                    dominant = np.zeros_like(power, dtype=bool)
                    for index in measured['dominant']:
                        dominant[tuple(index)] = True
                        dominant[tuple((-k)%p for k in index)] = True
                    masks = dict(original=np.ones_like(dominant), dominant=dominant,
                                 nondominant=~dominant, sum=masks['sum'], off_diagonal=~(np.indices(power.shape)[0]==np.indices(power.shape)[1]),
                                 **{'frequency_'+'_'.join(map(str,index)): _single_mask(index,p) for index in measured['dominant']})
                    measured['reconstruction_topology'] = {}
                    from .study_analysis import measure, geometry
                    for key,mask in masks.items():
                        cloud = f.reconstruct(coeff,mask,2).reshape(p*p,-1).numpy()[indices['probes']]
                        normalized, rms, rank = geometry(cloud)
                        if normalized is None:
                            measured['reconstruction_topology'][key] = None
                            continue
                        metrics, diagrams, curves = measure(normalized, np.linspace(0,4,201))
                        if maxdim == 2:
                            from ripser import ripser
                            from .study_analysis import finite_diagram, betti_curve
                            diagrams = ripser(normalized,maxdim=2)['dgms']
                            curves = [betti_curve(d,np.linspace(0,4,201)) for d in diagrams]
                            metrics['h2_total_finite_persistence'] = float(np.diff(finite_diagram(diagrams[2])).sum())
                        measured['reconstruction_topology'][key] = dict(metrics=metrics,rms=rms,effective_rank=rank)
                        for dim,diagram in enumerate(diagrams):
                            arrays[f'{name}_{key}_h{dim}_diagram'] = diagram
                        arrays[f'{name}_{key}_betti'] = np.asarray(curves)
                row['layers'][name] = measured
            np.savez_compressed(output/f'spectra_{step:08d}.npz', **arrays)
            write(output/f'fourier_{step:08d}.json',row)
            records.append(row)
        timing = events(records)
        write(output/'manifest.json',dict(schema_version=1, config=saved['config'], task=task,
            costs=costs, logits=logits, controls=controls, reconstructions=reconstructions,
            maxdim=maxdim, fixed_frequencies=fixed,
            criteria=dict(concentration='non-DC top-3 pair energy >= .8 for 3 checkpoints',
                          alignment='non-DC sum alignment >= .8 for 3 checkpoints',
                          units='completed optimizer steps, not dataset epochs'),
            behavior=behavioral_timing(saved['history']), events=timing,
            source={name:Path(__file__).with_name(name).read_text() for name in ('fourier.py','fourier_study.py')},
            torch_version=str(torch.__version__), numpy_version=np.__version__))
    plot(records,output)
    return records


def _single_mask(index,p):
    mask = np.zeros((p,p),bool)
    mask[tuple(index)] = mask[tuple((-k)%p for k in index)] = True
    return mask


def events(records):
    result = {}
    for name in records[0]['layers']:
        rows = [r['layers'][name] for r in records]
        def onset(predicate):
            return next((records[i]['step'] for i in range(len(rows)-2)
                         if all(predicate(r) for r in rows[i:i+3])),None)
        def maximum(key):
            eligible = [(r['step'],r['layers'][name]['temporal']) for r in records]
            eligible = [(s,m[key]) for s,m in eligible if m and m.get(key) is not None]
            return max(eligible,key=lambda item:item[1])[0] if eligible else None
        result[name] = dict(concentration_onset=onset(lambda r:(r['nonconstant']['topk']['3'] or 0)>=.8),
            sum_alignment_onset=onset(lambda r:(r['regions'].get('sum',{}).get('fraction') or 0)>=.8),
            maximum_spectral_change=maximum('tv'), maximum_velocity=maximum('velocity'))
    return result


def plot(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    steps = [r['step'] for r in records]
    for name in records[0]['layers']:
        fig, axes = plt.subplots(3,3,figsize=(13,10))
        getters = [('nonconstant',k) for k in ('energy','normalized_entropy','effective_count')]
        getters += [('temporal',k) for k in ('velocity','speed_acceleration','tv','js')]
        for ax,(group,key) in zip(axes.flat,getters):
            ax.plot(steps,[(r['layers'][name].get(group) or {}).get(key) for r in records],marker='.')
            ax.set(title=key,xlabel='optimizer step')
        for region in ('sum','difference','task_line'):
            values = [r['layers'][name]['regions'].get(region,{}).get('fraction') for r in records]
            if any(v is not None for v in values):
                axes.flat[7].plot(steps,values,label=region)
        axes.flat[7].set(title='nonconstant alignment',xlabel='optimizer step')
        if axes.flat[7].lines:
            axes.flat[7].legend()
        for key in ('train_accuracy','heldout_accuracy'):
            axes.flat[8].plot(steps,[(r['behavior'] or {}).get(key) for r in records],label=key)
        axes.flat[8].legend()
        fig.tight_layout(); fig.savefig(output/f'{name}_metrics.png'); plt.close(fig)
        powers = [np.load(output/f'spectra_{r["step"]:08d}.npz')[name+'_pair_energy'] for r in records]
        pair_ids=np.load(output/f'spectra_{steps[-1]:08d}.npz')[name+'_pair_ids']
        matrix=np.stack(powers)
        selected=np.argsort(-matrix[:,1:].max(0),kind='stable')[:8]+1
        fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
        for index in selected:
            axes[0].plot(steps,matrix[:,index],label=str(tuple(pair_ids[index])))
            ranks=np.argsort(np.argsort(-matrix[:,1:],axis=1,kind='stable'),axis=1,kind='stable')+1
            axes[1].plot(steps,ranks[:,index-1],label=str(tuple(pair_ids[index])))
        axes[0].set_ylabel('absolute pair energy'); axes[0].legend(fontsize=6)
        axes[1].set(ylabel='frequency rank',xlabel='optimizer step')
        axes[1].invert_yaxis(); fig.tight_layout()
        fig.savefig(output/f'{name}_trajectories.png'); plt.close(fig)
        fig,ax = plt.subplots()
        ax.imshow(np.log10(np.stack(powers).T+1e-20),aspect='auto',origin='lower')
        ax.set(xlabel='checkpoint index (steps in JSON)',ylabel='conjugate orbit',title=name+' log10 absolute energy')
        fig.savefig(output/f'{name}_heatmap.png'); plt.close(fig)
        power = np.load(output/f'spectra_{steps[-1]:08d}.npz')[name+'_power']
        if power.ndim == 2:
            fig,ax=plt.subplots(); ax.imshow(np.log10(power+1e-20),origin='lower')
            ax.set(xlabel='k_b',ylabel='k_a',title=f'{name}, step {steps[-1]}')
            fig.savefig(output/f'{name}_spectrum.png'); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',nargs='+',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--logits',action='store_true')
    parser.add_argument('--controls',action='store_true')
    parser.add_argument('--reconstructions',action='store_true')
    parser.add_argument('--memory-mib',type=int,default=2048)
    parser.add_argument('--maxdim',type=int,choices=(1,2),default=1)
    parser.add_argument('--fixed-frequencies',help='JSON mapping layer names to canonical frequency tuples from an independent discovery run')
    args=parser.parse_args()
    torch.set_num_threads(1)
    analyze(sorted(set(p for pattern in args.checkpoints for p in glob.glob(pattern))),
            args.output_dir,logits=args.logits,controls=args.controls,
            reconstructions=args.reconstructions,memory_mib=args.memory_mib,
            maxdim=args.maxdim,fixed_frequencies=args.fixed_frequencies)


if __name__=='__main__':
    main()
