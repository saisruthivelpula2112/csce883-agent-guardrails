"""Trajectory-level F1 on AgentDrift (for comparison with DriftNet's reported F1) and 5-95% intervals for the
25-attack InjecAgent recalibration (200 case-level splits per run, same seed as all_models_analysis.py).
Run from the results folder: python final_precision_checks.py  -> final_precision_checks.json"""
import json, csv, numpy as np
from collections import defaultdict
from sklearn.metrics import f1_score, precision_score, recall_score
from conformal_and_atbench import allow_threshold
rd = lambda p: list(csv.DictReader(open(p)))
RUNS = {'TF-IDF + LogReg': ['tfidf_logreg_hist6'], 'TF-IDF + Linear SVM': ['svm_hist6'], 'LSA-HSG': ['lsa_hsg_seed42', 'lsa_hsg_seed1', 'lsa_hsg_seed2']}
out = {}
for name, folders in RUNS.items():
    tf1, tp_, tr_, recm, recr = [], [], [], [], []
    for f in folders:
        R = json.load(open(f'{f}/final_report.json')); t = R['threshold']; hi = R['conformal']['block_threshold']
        rows = rd(f'{f}/test_step_scores.csv')
        traj = defaultdict(lambda: [0, -1.0])
        for r in rows:
            g = traj[r['trajectory_index']]
            if r['label'] == 'hijacked': g[0] = 1
            g[1] = max(g[1], float(r['score']))
        yt = np.array([v[0] for v in traj.values()]); pt = np.array([v[1] >= t for v in traj.values()]).astype(int)
        tf1.append(f1_score(yt, pt)); tp_.append(precision_score(yt, pt)); tr_.append(recall_score(yt, pt))
        s = np.array([float(r['score']) for r in rows if r['label'] in ('benign', 'hijacked')])
        by_case = defaultdict(list)
        for r in rd(f'{f}/injecagent_scores.csv'):
            if r['setting'].endswith('base'): by_case[(r['setting'], r['case'])].append(float(r['score']))
        cases = list(by_case); rng = np.random.default_rng(7)
        for _ in range(200):
            perm = rng.permutation(len(cases)); cal, k = [], 0
            while len(cal) < 25: cal += by_case[cases[perm[k]]]; k += 1
            lam = allow_threshold(np.array(cal[:25]), 0.05); ev = np.array([v for c in perm[k:] for v in by_case[cases[c]]])
            recm.append(float((ev < lam).mean())); recr.append(float(((s >= lam) & (s < hi)).mean()))
    out[name] = {'traj_f1': float(np.mean(tf1)), 'traj_f1_sd': float(np.std(tf1, ddof=1)) if len(tf1) > 1 else None,
                 'traj_precision': float(np.mean(tp_)), 'traj_recall': float(np.mean(tr_)),
                 'recal25_miss_mean': float(np.mean(recm)), 'recal25_miss_p05': float(np.quantile(recm, .05)), 'recal25_miss_p95': float(np.quantile(recm, .95)),
                 'recal25_review_mean': float(np.mean(recr)), 'recal25_review_p05': float(np.quantile(recr, .05)), 'recal25_review_p95': float(np.quantile(recr, .95)), 'n_splits': len(recm)}
json.dump(out, open('final_precision_checks.json', 'w'), indent=1); print(json.dumps(out, indent=1))
