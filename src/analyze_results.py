"""Aggregate results/raw/*.json into tables + plots for the paper."""
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

RAW = Path('results/raw')
OUT = Path('results')


def main():
    records = []
    for f in sorted(RAW.glob('*_w*_t*.json')):
        with open(f) as fh:
            r = json.load(fh)
        # filename: lr_w4_t2.json
        parts = f.stem.split('_')
        r['trial'] = int(parts[2][1:])
        # Normalize column name across older runs
        if 'num_threads' in r:
            r['num_cores'] = r['num_threads']
        elif 'num_cores' not in r:
            r['num_cores'] = int(parts[1][1:])
        records.append(r)

    if not records:
        raise SystemExit(f"No results in {RAW}")

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} trial results\n")
    cols = ['algorithm', 'num_cores', 'trial', 'train_time_sec',
            'accuracy', 'weighted_f1', 'macro_f1']
    print(df[cols].to_string(index=False))

    agg = (df.groupby(['algorithm', 'num_cores'])
             .agg(train_time_median=('train_time_sec', 'median'),
                  train_time_min=('train_time_sec', 'min'),
                  train_time_max=('train_time_sec', 'max'),
                  accuracy=('accuracy', 'median'),
                  weighted_f1=('weighted_f1', 'median'),
                  macro_f1=('macro_f1', 'median'))
             .reset_index())

    agg['speedup'] = 0.0
    agg['efficiency'] = 0.0
    for algo in agg['algorithm'].unique():
        mask = agg['algorithm'] == algo
        baseline = agg.loc[mask & (agg['num_cores'] == 1), 'train_time_median'].iloc[0]
        agg.loc[mask, 'speedup'] = baseline / agg.loc[mask, 'train_time_median']
        agg.loc[mask, 'efficiency'] = agg.loc[mask, 'speedup'] / agg.loc[mask, 'num_cores']

    OUT.mkdir(parents=True, exist_ok=True)
    agg.to_csv(OUT / 'summary.csv', index=False)
    print(f"\nSummary CSV: {OUT/'summary.csv'}")
    print(agg.to_string(index=False))

    base = agg[agg['num_cores'] == 1][['algorithm', 'train_time_median',
                                         'accuracy', 'weighted_f1', 'macro_f1']]
    base.columns = ['algorithm', 'training_time_s', 'accuracy', 'weighted_f1', 'macro_f1']
    base.to_csv(OUT / 'algorithm_comparison.csv', index=False)
    print(f"\nAlgorithm comparison CSV: {OUT/'algorithm_comparison.csv'}")
    print(base.to_string(index=False))

    sns.set_style('whitegrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    names = {'lr': 'Logistic Regression', 'rf': 'Random Forest'}
    colors = {'lr': '#1f77b4', 'rf': '#d62728'}
    for algo in sorted(agg['algorithm'].unique()):
        sub = agg[agg['algorithm'] == algo].sort_values('num_cores')
        axes[0].plot(sub['num_cores'], sub['speedup'], marker='o', linewidth=2,
                     label=names.get(algo, algo), color=colors.get(algo))
        axes[1].plot(sub['num_cores'], sub['efficiency'], marker='o', linewidth=2,
                     label=names.get(algo, algo), color=colors.get(algo))

    mx = agg['num_cores'].max()
    axes[0].plot([1, mx], [1, mx], '--', color='gray', alpha=0.5, label='Ideal (linear)')
    axes[1].axhline(y=1.0, linestyle='--', color='gray', alpha=0.5, label='Ideal (100%)')

    axes[0].set(xlabel='Number of threads', ylabel='Speedup (T₁ / Tₙ)',
                title='Speedup vs Number of Threads', xticks=[1, 2, 4, 8])
    axes[1].set(xlabel='Number of threads', ylabel='Efficiency (Speedup / N)',
                title='Parallel Efficiency vs Number of Threads',
                xticks=[1, 2, 4, 8], ylim=(0, 1.1))
    axes[0].legend()
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUT / 'speedup_efficiency.png', dpi=150)
    print(f"\nPlot: {OUT/'speedup_efficiency.png'}")


if __name__ == '__main__':
    main()
