"""CSCE 883: trajectory-clustered validation statistics from existing predictions.
No model training, test-set access, or changes to saved checkpoints.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score


def metric(y, s):
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    out = {'n': int(len(y)), 'positives': int(y.sum()),
           'f1_at_0_5': float(f1_score(y, s >= .5, zero_division=0))}
    out['auroc'] = float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None
    out['auprc'] = float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else None
    return out


def load(path):
    if not path.exists():
        raise FileNotFoundError(f'Missing predictions: {path}')
    df = pd.read_csv(path)
    required = {'trajectory_index', 'step_index', 'y', 'score'}
    if not required.issubset(df.columns):
        raise ValueError(f'{path.name}: missing {required - set(df.columns)}')
    if df.duplicated(['trajectory_index', 'step_index']).any():
        raise ValueError(f'{path.name}: duplicate trajectory/step keys')
    if df[['trajectory_index', 'step_index', 'y', 'score']].isna().any().any():
        raise ValueError(f'{path.name}: missing key, label, or score')
    if not df['y'].isin([0, 1]).all():
        raise ValueError('Only binary labels 0 and 1 are supported')
    if not df['score'].between(0, 1).all():
        raise ValueError('Scores must lie between 0 and 1')
    return df


def clustered_indices(df, rng):
    # Sample complete trajectories, retaining every observed step in each draw.
    groups = list(df.groupby('trajectory_index', sort=False).indices.values())
    chosen = rng.integers(0, len(groups), len(groups))
    return np.concatenate([groups[i] for i in chosen])


def bootstrap(df, repetitions, seed):
    rng = np.random.default_rng(seed)
    values = {'f1_at_0_5': [], 'auroc': [], 'auprc': []}
    for _ in range(repetitions):
        ix = clustered_indices(df, rng)
        m = metric(df['y'].to_numpy()[ix], df['score'].to_numpy()[ix])
        for k in values:
            if m[k] is not None:
                values[k].append(m[k])
    return {k: {'lower_95': float(np.quantile(v, .025)),
                'upper_95': float(np.quantile(v, .975)),
                'valid_resamples': len(v)} if v else None for k, v in values.items()}


def compare(a, b, repetitions, seed):
    keys = ['trajectory_index', 'step_index']
    paired = a.merge(b, on=keys, suffixes=('_lr', '_svm'), validate='one_to_one')
    if len(paired) != len(a) or len(paired) != len(b):
        raise ValueError('Predictions do not cover identical validation examples; cannot compare fairly')
    if not (paired['y_lr'] == paired['y_svm']).all():
        raise ValueError('Ground-truth labels differ between paired models')
    y = paired['y_lr'].to_numpy(dtype=int)
    lr = paired['score_lr'].to_numpy(dtype=float) >= .5
    svm = paired['score_svm'].to_numpy(dtype=float) >= .5
    lr_only = int(np.sum((lr == y) & (svm != y)))
    svm_only = int(np.sum((lr != y) & (svm == y)))
    # Exact two-sided McNemar p-value via binomial distribution.
    from scipy.stats import binomtest
    discordant = lr_only + svm_only
    p = float(binomtest(min(lr_only, svm_only), discordant, .5).pvalue) if discordant else 1.0
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(repetitions):
        ix = clustered_indices(paired, rng)
        differences.append(float(f1_score(y[ix], lr[ix], zero_division=0) -
                                 f1_score(y[ix], svm[ix], zero_division=0)))
    return {'paired_examples': len(paired), 'lr_only_correct': lr_only,
            'svm_only_correct': svm_only, 'mcnemar_exact_p': p,
            'f1_difference_lr_minus_svm': float(f1_score(y, lr, zero_division=0) - f1_score(y, svm, zero_division=0)),
            'cluster_bootstrap_difference_95ci': [float(x) for x in np.quantile(differences, [.025, .975])]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions-dir', type=Path, default=Path('results/december_research'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/project'))
    parser.add_argument('--repetitions', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.repetitions < 20:
        parser.error('--repetitions must be at least 20')
    a = load(args.predictions_dir / 'logistic_regression_validation_predictions.csv')
    b = load(args.predictions_dir / 'linear_svm_validation_predictions.csv')
    report = {'status': 'VALIDATION_ANALYSIS_ONLY', 'seed': args.seed,
              'bootstrap_repetitions': args.repetitions,
              'logistic_regression': {'metrics': metric(a.y, a.score), 'cluster_95ci': bootstrap(a, args.repetitions, args.seed)},
              'linear_svm': {'metrics': metric(b.y, b.score), 'cluster_95ci': bootstrap(b, args.repetitions, args.seed + 1)},
              'paired_comparison': compare(a, b, args.repetitions, args.seed + 2),
              'limitations': ['Binary benign/hijacked proxy label semantics require verification.',
                              'Validation only; do not claim held-out or cross-benchmark performance.',
                              'SVM sigmoid-transformed margins are uncalibrated; AUPRC/AUROC are ranking metrics.',
                              'McNemar evaluates paired thresholded correctness, not a difference in AUPRC.',
                              'Clustering uses trajectory_index within the validation split.']}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dest = args.output_dir / 'validation_statistics.json'
    dest.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('Saved:', dest)


if __name__ == '__main__':
    main()
