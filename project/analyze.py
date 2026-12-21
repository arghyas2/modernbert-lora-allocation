"""All tables and figures derive exclusively from saved research artifacts."""
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from .common import OUTPUT, DATA, read, write, digest

LENGTH_BINS = [0, 64, 128, 192, 256, float('inf')]

def aligned(a, b):
    a = pd.DataFrame(a).sort_values('example_id').reset_index(drop=True)
    b = pd.DataFrame(b).sort_values('example_id').reset_index(drop=True)
    assert a.example_id.is_unique and b.example_id.is_unique
    assert np.array_equal(a.example_id, b.example_id) and np.array_equal(a.true_label,b.true_label)
    return a,b

def bootstrap(differences, draws=2000):
    # Resample aligned examples jointly across paired seeds; conditional on these seeds.
    rng = np.random.default_rng(2026)
    delta = np.asarray(differences).mean(axis=0)
    means = [delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(draws)]
    return np.quantile(means,[.025,.975]).tolist()

def table(frame, path):
    frame.to_csv(path.with_suffix('.csv'), index=False)
    path.with_suffix('.md').write_text(frame.to_markdown(index=False) + '\n')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split', choices=['validation','test'], default='validation')
    p.add_argument('--bootstrap', type=int, default=0, metavar='DRAWS')
    a = p.parse_args()
    out = OUTPUT / 'analysis' / a.split
    out.mkdir(parents=True, exist_ok=True)
    records, predictions, curves, lengths, mistakes = [], {}, [], [], []
    protocols = set()
    for complete in sorted((OUTPUT/'research').glob('*/seed_*/complete.json')):
        run = complete.parent
        if not (run/f'{a.split}_metrics.json').exists():
            continue
        cfg, done, metric = read(run/'config.json'), read(complete), read(run/f'{a.split}_metrics.json')
        assert not cfg['smoke']
        protocols.add(digest(cfg['protocol']))
        name, seed = cfg['name'], cfg['seed']
        placement = name.rsplit('_',1)[0] if name != 'head_only' else 'head_only'
        records.append(dict(config=name, placement=placement, seed=seed, adapter_parameters=done['parameters']['adapter'],
                            total_parameters=done['parameters']['total'], accuracy=metric['accuracy'], macro_f1=metric['macro_f1'],
                            training_seconds=done['train_seconds'], wall_seconds=done['wall_seconds'],
                            gpu_allocated_gib=done['peak_allocated']/2**30, gpu_reserved_gib=done['peak_reserved']/2**30,
                            throughput=done['steady_examples_per_second'], steps=done['step'], examples=done['examples']))
        rows = pd.DataFrame(read(run/f'{a.split}_predictions.json'))
        predictions[(name,seed)] = rows.to_dict('records')
        rows['correct'] = rows.true_label == rows.predicted_label
        rows['length_bin'] = pd.cut(rows.token_length,LENGTH_BINS, right=True, include_lowest=True)
        for bucket, group in rows.groupby('length_bin', observed=False):
            lengths.append(dict(config=name,seed=seed,length_bin=str(bucket),count=len(group),accuracy=group.correct.mean()))
        bad = rows[~rows.correct].copy()
        bad['confidence'] = bad.probabilities.map(max)
        for row in bad.sort_values('confidence',ascending=False).head(10).to_dict('records'):
            row['length_bin'] = str(row['length_bin'])
            mistakes.append(dict(config=name,seed=seed,**row))
        fig, ax = plt.subplots(figsize=(6,5))
        ConfusionMatrixDisplay(confusion_matrix(rows.true_label, rows.predicted_label,labels=range(4)),display_labels=cfg['protocol']['data']['classes']).plot(ax=ax)
        ax.set_title(f'{name}, seed {seed}')
        fig.tight_layout(); fig.savefig(out/f'confusion_{name}_{seed}.png'); plt.close(fig)
        for epoch in read(run/'logs.json')['epochs']:
            curves.append(dict(config=name,seed=seed,epoch=epoch['epoch'],accuracy=epoch['accuracy']))
    assert records, f'No completed {a.split} results; no findings generated'
    assert len(protocols) == 1, 'Different experimental protocols cannot be pooled'
    frame = pd.DataFrame(records)
    table(frame,out/'runs')
    columns = ['accuracy','macro_f1','training_seconds','wall_seconds','gpu_allocated_gib','gpu_reserved_gib','throughput']
    summary = frame.groupby(['config','placement','adapter_parameters'])[columns].agg(['mean','std','count'])
    summary.columns = ['_'.join(x) for x in summary.columns]
    summary = summary.reset_index()
    table(summary,out/'summary')
    print(summary[['config','accuracy_mean','accuracy_std','accuracy_count','macro_f1_mean']].to_markdown(index=False))
    table(pd.DataFrame(lengths),out/'length_bins')
    table(pd.DataFrame(curves),out/'learning_curves')
    write(out/'representative_mistakes.json',mistakes)
    # Attach original text only if cached raw data is available; IDs always permit lookup.
    try:
        from datasets import load_dataset
        from datasets import DownloadConfig
        manifest = read(DATA/'manifest.json')
        raw = load_dataset(manifest['dataset'],revision=manifest['dataset_revision'],
                           download_config=DownloadConfig(local_files_only=True))['test' if a.split=='test' else 'train']
        for row in mistakes:
            row['text'] = raw[row['example_id']]['text']
        write(out/'representative_mistakes.json',mistakes)
    except (OSError, FileNotFoundError, ConnectionError):
        pass
    comparisons, disagreements = [], []
    for budget in ['low','medium','high']:
        for left,right in combinations([f'{place}_{budget}' for place in ['uniform','early_only','late_only']],2):
            seeds = sorted({s for n,s in predictions if n==left} & {s for n,s in predictions if n==right})
            deltas, gaps = [], []
            for seed in seeds:
                x,y = aligned(predictions[(left,seed)],predictions[(right,seed)])
                delta = (x.predicted_label==x.true_label).astype(float).to_numpy() - (y.predicted_label==y.true_label).astype(float).to_numpy()
                deltas.append(delta); gaps.append(delta.mean())
                for i in np.flatnonzero(x.predicted_label.to_numpy()!=y.predicted_label.to_numpy()):
                    disagreements.append(dict(left=left,right=right,seed=seed,example_id=int(x.example_id[i]),true_label=int(x.true_label[i]),left_prediction=int(x.predicted_label[i]),right_prediction=int(y.predicted_label[i])))
            if seeds:
                result = dict(left=left,right=right,budget=budget,paired_seeds=seeds,n=len(seeds),mean_accuracy_gap=float(np.mean(gaps)),
                              std_accuracy_gap=float(np.std(gaps,ddof=1)) if len(gaps)>1 else None)
                if a.bootstrap:
                    assert a.split=='test', 'Bootstrap is intended for finalized test comparisons'
                    result['paired_example_bootstrap_95ci'] = bootstrap(deltas,a.bootstrap)
                comparisons.append(result)
    write(out/'paired_comparisons.json',comparisons)
    table(pd.DataFrame(comparisons),out/'paired_comparisons')
    write(out/'prediction_disagreements.json',disagreements)
    for x,y,filename in [('adapter_parameters','accuracy_mean','accuracy_budget'),('training_seconds_mean','accuracy_mean','time_accuracy'),('gpu_allocated_gib_mean','accuracy_mean','memory_accuracy')]:
        fig,ax=plt.subplots()
        for placement,g in summary.groupby('placement'):
            g=g.sort_values('adapter_parameters')
            ax.errorbar(g[x],g[y],yerr=g.accuracy_std.fillna(0),marker='o',label=placement)
        ax.set(xlabel=x,ylabel=f'{a.split} accuracy (mean ± sample SD)'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{filename}.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6))
    curves=pd.DataFrame(curves)
    for name,g in curves.groupby('config'):
        g=g.groupby('epoch').accuracy.mean()
        ax.plot(g.index,g.values,marker='o',label=name)
    ax.set(xlabel='Epoch',ylabel='Validation accuracy'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/'learning_curves.png'); plt.close(fig)
    print('Analysis saved:',out)

if __name__ == '__main__':
    main()
