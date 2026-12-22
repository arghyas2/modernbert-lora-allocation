"""Turn saved predictions and cost records into comparisons (report §§3.5–5).

Run after train for validation or after evaluate for final test analysis.
Read metrics, predictions, timings and logs from common.OUTPUT. Write tables,
plots and error records under analysis for the chosen split. No model is
fitted or scored here.

The tables support the report. The plots here show individual confusion
matrices and mean validation curves. Figure 2 also pools confusion counts
and selects particular curves. Section 4.3 compares gaps across budgets.
These additional report summaries are separate from this command.

Read the two axes of Table 3 separately. At a fixed budget, uniform won
on mean test accuracy in this study. Within each placement, higher budgets
improved mean accuracy. Uniform changes both per-layer rank and coverage,
so attributing its advantage to coverage alone remains a hypothesis.
"""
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
    """Put two predictions for the same article on the same row.

    Args:
        a: First collection of prediction records from runtime.predict.
        b: Second collection for the same split and training seed.

    Returns:
        Two DataFrames sorted by article ID with fresh row indices.

    Raises:
        AssertionError: An ID repeats or IDs or true labels differ.
    """
    a = pd.DataFrame(a).sort_values('example_id').reset_index(drop=True)
    b = pd.DataFrame(b).sort_values('example_id').reset_index(drop=True)
    # Sorting alone cannot detect a dropped or duplicated article.
    # Check identities and targets before comparing correctness by position.
    assert a.example_id.is_unique and b.example_id.is_unique
    assert np.array_equal(a.example_id, b.example_id) and np.array_equal(a.true_label,b.true_label)
    return a,b

def bootstrap(differences, draws=2000):
    """Estimate a paired accuracy-gap interval conditional on fitted models.

    Args:
        differences: Array-like [S, N] for S matched seeds and N articles.
            Each entry is left correctness minus right correctness, in
            {-1, 0, 1}. Each column must identify the same article across seeds.
        draws: Positive number of resampled datasets. Direct calls default
            to 2,000. The CLI passes its chosen count when enabled.
            The archived test intervals match 2,000 draws. To reproduce
        the report (§3.5), the corresponding options are --split test
        --bootstrap 10000.

    Returns:
        Lower and upper percentile endpoints as accuracy fractions. If zero
        lies inside, the comparison does not clearly establish which model
        performs better. This does not prove equal accuracy. Intervals are
        exploratory, without a multiple-comparison correction.
    """
    # Resample aligned examples jointly across paired seeds; conditional on these seeds.
    rng = np.random.default_rng(2026)
    # Average along the seed axis first, leaving one effect per article
    # [N]. Each sampled ID thus carries both models and all paired seeds
    # together. This measures test-sample uncertainty while holding fitted
    # models fixed, without treating S*N rows as independent articles.
    delta = np.asarray(differences).mean(axis=0)
    # Each draw samples N indices independently WITH replacement. In
    # 7,600 selections some IDs repeat and others disappear. There are
    # N**N possible ordered lists, so thousands of draws require no new
    # articles. Each list yields one resampled mean accuracy gap.
    means = [delta[rng.integers(0,len(delta),len(delta))].mean() for _ in range(draws)]
    # Retain the central 95% by cutting 2.5% from each tail. The fixed
    # generator seed makes the sequence of resamples repeatable.
    return np.quantile(means,[.025,.975]).tolist()

def table(frame, path):
    """Export the same rows for numerical reuse and human inspection.

    Args:
        frame: pandas DataFrame whose columns already include row identifiers.
        path: Path stem in an existing directory for CSV and Markdown output.
    """
    frame.to_csv(path.with_suffix('.csv'), index=False)
    path.with_suffix('.md').write_text(frame.to_markdown(index=False) + '\n')

def main():
    """Aggregate completed records for the requested split.

    The CLI defaults to validation with bootstrap disabled. Positive
    --bootstrap counts are for test comparisons. Runs lacking split
    metrics are skipped, so check the counts in each output. Runs must
    share one saved protocol. Existing analysis exports may be replaced.
    """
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
        # Separate placement from budget. The head-only reference has
        # no LoRA budget and remains a distinct group.
        placement = name.rsplit('_',1)[0] if name != 'head_only' else 'head_only'
        # Keep adapter and total trainable counts separate. Divide bytes
        # by 2^30 to get GiB. Throughput is measured in examples/second.
        # In §4.4, a relative cost saving is 100*(old-new)/old percent.
        # An accuracy loss is 100*(old-new) percentage points when both
        # accuracies are fractions. For uniform high versus late-only
        # high, 93.35% to 92.51% costs 0.84 points, while 748.2 to
        # 518.0 training seconds saves about 30.8%.
        records.append(dict(config=name, placement=placement, seed=seed, adapter_parameters=done['parameters']['adapter'],
                            total_parameters=done['parameters']['total'], accuracy=metric['accuracy'], macro_f1=metric['macro_f1'],
                            training_seconds=done['train_seconds'], wall_seconds=done['wall_seconds'],
                            gpu_allocated_gib=done['peak_allocated']/2**30, gpu_reserved_gib=done['peak_reserved']/2**30,
                            throughput=done['steady_examples_per_second'], steps=done['step'], examples=done['examples']))
        rows = pd.DataFrame(read(run/f'{a.split}_predictions.json'))
        predictions[(name,seed)] = rows.to_dict('records')
        rows['correct'] = rows.true_label == rows.predicted_label
        # Right-closed bins put 64 tokens in the first bin and 65 in
        # the next. Length is measured before truncation. The mean of
        # Boolean correctness gives accuracy. Empty bins have undefined
        # means. Tiny bins offer weak evidence about length effects (§5.3).
        rows['length_bin'] = pd.cut(rows.token_length,LENGTH_BINS, right=True, include_lowest=True)
        for bucket, group in rows.groupby('length_bin', observed=False):
            lengths.append(dict(config=name,seed=seed,length_bin=str(bucket),count=len(group),accuracy=group.correct.mean()))
        # Rank errors by predicted-class probability. These ten examples
        # per run illustrate confident failures (§5.2). This selection
        # cannot estimate how common ambiguous labels are.
        bad = rows[~rows.correct].copy()
        bad['confidence'] = bad.probabilities.map(max)
        for row in bad.sort_values('confidence',ascending=False).head(10).to_dict('records'):
            row['length_bin'] = str(row['length_bin'])
            mistakes.append(dict(config=name,seed=seed,**row))
        fig, ax = plt.subplots(figsize=(6,5))
        # Cell [i,j] counts true class i predicted as j. The diagonal
        # counts correct decisions. For Figure 2(b), sum uniform-high
        # matrices over seeds and scale each row to 100% of its total.
        # Three decisions per article are repeated outcomes. In §5.1,
        # the Business -> Sci/Tech cell contains 498 errors and the
        # reverse cell 290. Together they account for 788 of 1,516
        # errors, about 52%, across the three uniform-high models.
        ConfusionMatrixDisplay(confusion_matrix(rows.true_label, rows.predicted_label,labels=range(4)),display_labels=cfg['protocol']['data']['classes']).plot(ax=ax)
        ax.set_title(f'{name}, seed {seed}')
        fig.tight_layout(); fig.savefig(out/f'confusion_{name}_{seed}.png'); plt.close(fig)
        # Logs always describe validation curves, even when the other
        # outputs summarize test scores from a selected checkpoint.
        for epoch in read(run/'logs.json')['epochs']:
            curves.append(dict(config=name,seed=seed,epoch=epoch['epoch'],accuracy=epoch['accuracy']))
    assert records, f'No completed {a.split} results; no findings generated'
    assert len(protocols) == 1, 'Different experimental protocols cannot be pooled'
    frame = pd.DataFrame(records)
    table(frame,out/'runs')
    columns = ['accuracy','macro_f1','training_seconds','wall_seconds','gpu_allocated_gib','gpu_reserved_gib','throughput']
    # For n seed values x_i, the arithmetic mean m is sum(x_i)/n.
    # pandas uses sample SD = sqrt(sum((x_i-m)^2)/(n-1)). Estimating m
    # constrains deviations to sum to zero, leaving n-1 free deviations.
    # Three seeds give only two degrees of freedom, so this is a limited
    # description of training variability (§6).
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
        # Validation IDs index the official training rows. Test IDs
        # refer to a separate sequence also starting at zero.
        raw = load_dataset(manifest['dataset'],revision=manifest['dataset_revision'],
                           download_config=DownloadConfig(local_files_only=True))['test' if a.split=='test' else 'train']
        for row in mistakes:
            row['text'] = raw[row['example_id']]['text']
        write(out/'representative_mistakes.json',mistakes)
    except (OSError, FileNotFoundError, ConnectionError):
        pass
    comparisons, disagreements = [], []
    for budget in ['low','medium','high']:
        # Compare at the same budget b. Equation (4) calls the uniform
        # minus late-only gap g_b. To study g_high - g_low one would
        # subtract corresponding per-article gaps across budgets before
        # resampling. These comparisons stay within each budget.
        for left,right in combinations([f'{place}_{budget}' for place in ['uniform','early_only','late_only']],2):
            # Intersect seeds to match initial heads and article order
            # even when only part of the inventory has been scored.
            seeds = sorted({s for n,s in predictions if n==left} & {s for n,s in predictions if n==right})
            deltas, gaps = [], []
            for seed in seeds:
                x,y = aligned(predictions[(left,seed)],predictions[(right,seed)])
                # A left-only success contributes +1, a right-only
                # success -1, and both correct or both wrong contribute
                # 0. The mean equals the accuracy gap for this seed.
                delta = (x.predicted_label==x.true_label).astype(float).to_numpy() - (y.predicted_label==y.true_label).astype(float).to_numpy()
                deltas.append(delta); gaps.append(delta.mean())
                # Two different wrong labels also count as a
                # disagreement even though the correctness gap is zero.
                for i in np.flatnonzero(x.predicted_label.to_numpy()!=y.predicted_label.to_numpy()):
                    disagreements.append(dict(left=left,right=right,seed=seed,example_id=int(x.example_id[i]),true_label=int(x.true_label[i]),left_prediction=int(x.predicted_label[i]),right_prediction=int(y.predicted_label[i])))
            if seeds:
                # Average matched seed gaps. ddof=1 uses the same sample
                # variance denominator as above. One seed cannot give an
                # estimate of across-seed variation.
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
            # Bars show seed SD, separate from the bootstrap interval.
            # A missing SD is plotted with zero extent only for display.
            ax.errorbar(g[x],g[y],yerr=g.accuracy_std.fillna(0),marker='o',label=placement)
        ax.set(xlabel=x,ylabel=f'{a.split} accuracy (mean ± sample SD)'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{filename}.png'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6))
    curves=pd.DataFrame(curves)
    for name,g in curves.groupby('config'):
        # Average each epoch over available seeds to compare validation
        # trajectories on a common time axis.
        g=g.groupby('epoch').accuracy.mean()
        ax.plot(g.index,g.values,marker='o',label=name)
    ax.set(xlabel='Epoch',ylabel='Validation accuracy'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out/'learning_curves.png'); plt.close(fig)
    print('Analysis saved:',out)

if __name__ == '__main__':
    main()
