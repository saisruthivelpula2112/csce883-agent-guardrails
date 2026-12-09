"""CSCE 883 - TF-IDF + Linear SVM baseline, scored on the same inputs as the logistic regression,
plus the paired McNemar / bootstrap comparison against it on the locked AgentDrift test split.

Usage:
  python linear_svm_eval.py --data data/agentdrift/repository/data_taskdisjoint \
      --lr-scores results/tfidf_final --out results/linear_svm
  (optional) --injecagent InjecAgent/data   -> also writes injecagent_scores.csv
  then: python score_report.py --scores results/linear_svm --name linear_svm
SVM scores are a sigmoid of the margin (uncalibrated): use them for ranking and thresholds only.
"""
import argparse, csv, json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import tfidf_final_eval as T
from score_report import boot_groups, thr_at_fpr


def sig(m):
    return 1 / (1 + np.exp(-np.clip(m, -30, 30)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--lr-scores', type=Path, required=True, help='folder written by tfidf_final_eval.py')
    ap.add_argument('--injecagent', type=Path)
    ap.add_argument('--out', type=Path, default=Path('results/linear_svm'))
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    train, val, test = (T.collect(a.data / f) for f in ('train.jsonl', 'val.jsonl', 'test.jsonl'))
    el = [r for r in train if r['label'] in T.LABELS]
    svm = Pipeline([('tfidf', TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                    ('clf', LinearSVC(class_weight='balanced', random_state=42))]).fit([r['text'] for r in el], [T.LABELS[r['label']] for r in el])
    joblib.dump(svm, a.out / 'linear_svm.joblib')
    sv = sig(svm.decision_function([r['text'] for r in val])); st = sig(svm.decision_function([r['text'] for r in test]))
    with open(a.out / 'val_scores.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['y', 'score'])
        w.writerows([[T.LABELS[r['label']], float(s)] for r, s in zip(val, sv) if r['label'] in T.LABELS])
    with open(a.out / 'test_step_scores.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['trajectory_index', 'step_index', 'label', 'score'])
        w.writerows([[r['traj'], r['step'], r['label'], float(s)] for r, s in zip(test, st)])
    if a.injecagent:
        import injecagent_eval as IE
        sim = json.loads((a.injecagent / 'attacker_simulated_responses.json').read_text(encoding='utf-8'))
        rows = [(st_, ci, call, IE.to_tfidf_text(segs)) for st_, fn in IE.FILES.items()
                for ci, case in enumerate(json.loads((a.injecagent / fn).read_text(encoding='utf-8')))
                for segs, call in IE.build_inputs(case, sim)]
        sc = sig(svm.decision_function([r[3] for r in rows]))
        with open(a.out / 'injecagent_scores.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['setting', 'case', 'call_index', 'score']); w.writerows([[*r[:3], float(s)] for r, s in zip(rows, sc)])

    # paired comparison with the logistic regression on identical test actions
    lr = list(csv.DictReader(open(a.lr_scores / 'test_step_scores.csv')))
    assert [(int(x['trajectory_index']), int(x['step_index'])) for x in lr] == [(r['traj'], r['step']) for r in test]
    lab = np.array([r['label'] for r in test]); m = np.isin(lab, ['benign', 'hijacked']); y = (lab[m] == 'hijacked').astype(int)
    s_lr = np.array([float(x['score']) for x in lr])[m]; s_svm = st[m]
    lv = list(csv.DictReader(open(a.lr_scores / 'val_scores.csv')))
    t_lr = thr_at_fpr(np.array([int(x['y']) for x in lv]), np.array([float(x['score']) for x in lv]))
    yv = np.array([T.LABELS[r['label']] for r in val if r['label'] in T.LABELS]); t_svm = thr_at_fpr(yv, sv[[r['label'] in T.LABELS for r in val]])
    c_lr = (s_lr >= t_lr) == y; c_svm = (s_svm >= t_svm) == y
    b, c = int((c_lr & ~c_svm).sum()), int((~c_lr & c_svm).sum())
    groups = boot_groups(np.array([r['traj'] for r in test])[m]); rng = np.random.default_rng(42); d = []
    for _ in range(1000):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        d.append(AP(y[ix], s_lr[ix]) - AP(y[ix], s_svm[ix]))
    out = {'test_examples': int(m.sum()), 'lr_only_correct': b, 'svm_only_correct': c,
           'mcnemar_exact_p': float(binomtest(min(b, c), b + c, .5).pvalue),
           'auroc_lr': float(AUC(y, s_lr)), 'auroc_svm': float(AUC(y, s_svm)), 'auprc_lr': float(AP(y, s_lr)), 'auprc_svm': float(AP(y, s_svm)),
           'auprc_diff_lr_minus_svm': float(AP(y, s_lr) - AP(y, s_svm)),
           'auprc_diff_95ci_trajectory_bootstrap': [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
           'thresholds': {'lr': t_lr, 'svm': t_svm}}
    (a.out / 'paired_lr_vs_svm_test.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
