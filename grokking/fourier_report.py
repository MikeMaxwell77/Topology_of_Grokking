"""Exact-step joins with existing topology/algebra, independent-run event uncertainty."""
import argparse
import json
from pathlib import Path

from .algebra_report import bootstrap_mean, lag_correlations
from .fourier_study import write


def summarize(directories, output_dir):
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError('use a fresh report directory')
    groups,seen,joined={},set(),[]
    for directory in directories:
        root=Path(directory)
        manifest=json.loads((root/'fourier/manifest.json').read_text())
        config=dict(manifest['config']); seed=config.pop('seed')
        protocol={k:manifest.get(k) for k in ('logits','controls','reconstructions','source','criteria','maxdim','fixed_frequencies')}
        key=json.dumps([manifest['task'],config,protocol],sort_keys=True)
        if (key,seed) in seen:
            raise ValueError('duplicate seed: checkpoints are not independent runs')
        seen.add((key,seed))
        algebra={r['step']:r for r in (json.loads(p.read_text()) for p in (root/'algebra').glob('algebra_*.json'))}
        topo_path=root/'topology/metrics.json'
        topology=json.loads(topo_path.read_text()) if topo_path.exists() else []
        fourier_rows=[json.loads(p.read_text()) for p in sorted((root/'fourier').glob('fourier_*.json'))]
        if topology:
            metadata=json.loads((root/'topology/analysis.json').read_text())
            if metadata['config'] != manifest['config'] or manifest['task'] != 'addition':
                raise ValueError('topology configuration/task mismatch')
            if all('checkpoint' in r for r in fourier_rows) and set(metadata['checkpoints']) != {r['checkpoint'] for r in fourier_rows}:
                raise ValueError('topology checkpoint paths mismatch')
        for layer,events in manifest['events'].items():
            generalization=manifest['behavior']['generalization_step']
            values=dict(events,grokking=generalization,
                        concentration_minus_grokking=events['concentration_onset']-generalization
                        if events['concentration_onset'] is not None and generalization is not None else None)
            for event,value in values.items():
                groups.setdefault((key,layer,event),[]).append(value)
        local={}
        for path in sorted((root/'fourier').glob('fourier_*.json')):
            row=json.loads(path.read_text()); step=row['step']
            # SHA equality establishes that algebra and Fourier used the same weights.
            alg=algebra.get(step)
            if alg and alg['checkpoint_sha256'] != row['checkpoint_sha256']:
                raise ValueError('algebra checkpoint hash mismatch')
            for layer,metrics in row['layers'].items():
                candidates=[t for t in topology if t['step']==step and t['representation']==layer
                            and t['geometry']=='rms_normalized' and t['valid']]
                topo=candidates[0] if candidates else None
                item=dict(run=str(root),task=manifest['task'],seed=seed,step=step,layer=layer,
                          fourier=metrics,behavior=row['behavior'],
                          algebra=alg['layers'].get(layer) if alg else None,topology=topo)
                joined.append(item); local.setdefault(layer,[]).append(item)
        lags={}
        for layer,items in local.items():
            eligible=[i for i in items if i['topology'] and 'sum' in i['fourier']['regions']]
            lags[layer]=lag_correlations([i['step'] for i in eligible],
                [i['fourier']['regions']['sum']['fraction'] for i in eligible],
                [i['topology']['h1_total_finite_persistence'] for i in eligible])
            spikes,collapses=[],[]
            for first,second in zip(eligible,eligible[1:]):
                before=first['topology']['h1_total_finite_persistence']
                after=second['topology']['h1_total_finite_persistence']
                if before>1e-6 and after>=2*before:
                    spikes.append(second['step'])
                if before>1e-6 and after<=.5*before:
                    collapses.append(second['step'])
            lags[layer].update(spike_steps=spikes,collapse_steps=collapses,
                topology_rule='successive H1 finite persistence >=2x or <=.5x; prior >1e-6')
            onset=manifest['events'][layer]['concentration_onset']
            for label,values in (('topology_spike',spikes),('topology_collapse',collapses)):
                event=values[0] if values else None
                groups.setdefault((key,layer,label),[]).append(event)
                groups.setdefault((key,layer,label+'_minus_fourier_onset'),[]).append(
                    event-onset if event is not None and onset is not None else None)
        write(output/f'lags_{len(seen)}.json',lags)
    write(output/'aligned.json',joined)
    write(output/'events.json',[dict(protocol=json.loads(k),layer=l,event=e,
        observed_seed_count=len(v),absent_count=sum(x is None for x in v),
        **bootstrap_mean(v)) for (k,l,e),v in groups.items()])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for index,run in enumerate(sorted(set(i['run'] for i in joined))):
        fig,axes=plt.subplots(4,1,figsize=(9,12),sharex=True)
        for layer in sorted(set(i['layer'] for i in joined if i['run']==run)):
            items=[i for i in joined if i['run']==run and i['layer']==layer]
            steps=[i['step'] for i in items]
            series=[[(i['fourier']['regions'].get('sum') or {}).get('fraction') for i in items],
                    [i['topology']['h1_total_finite_persistence'] if i['topology'] else None for i in items],
                    [i['algebra']['equivalence']['complete']['q'] if i['algebra'] else None for i in items],
                    [(i['behavior'] or {}).get('heldout_accuracy') for i in items]]
            for ax,values in zip(axes,series):
                ax.plot(steps,values,label=layer)
        for ax,title in zip(axes,('sum alignment','H1 persistence','equivalence separation','heldout accuracy')):
            ax.set_ylabel(title); ax.legend(fontsize=6)
        axes[-1].set_xlabel('optimizer step'); fig.tight_layout()
        fig.savefig(output/f'aligned_{index}.png'); plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',nargs='+',required=True,help='roots containing fourier/, algebra/, topology/')
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    summarize(args.runs,args.output_dir)
