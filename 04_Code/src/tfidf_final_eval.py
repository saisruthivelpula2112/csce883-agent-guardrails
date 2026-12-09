"""CSCE 883 - TF-IDF final evaluation on AgentDrift (CPU, ~5-10 min).

Protocol (fixed before looking at test):
  * Model: TF-IDF (1-2 grams, 30k features, min_df=2, sublinear) + balanced LogReg,
    identical to project.py (task + last 3 observations + proposed action).
  * Train on ALL train benign/hijacked actions; choose the 5%-FPR threshold on validation only.
  * Score the locked test split once.

Outputs (results/tfidf_final/):
  metrics.json                 P1 step metrics, hard-negative FPR, prevention rate,
                               injection-point accuracy, trajectory AUROC (eligible-only AND all-actions),
                               provenance ablation, trajectory-clustered bootstrap CIs
  val_scores.csv / test_scores_eligible.csv   y,score for conformal_and_atbench.py
  test_step_scores.csv         every tool action in test (all four labels) with its score
  test_trajectory_scores.csv   max-pooled trajectory scores (use for Gap 1 / McNemar)
  model_with_provenance.joblib saved pipeline (use it to score ATBench)

Usage:  python tfidf_final_eval.py --data DIR_WITH_train_val_test_jsonl --out results/tfidf_final
"""
import argparse, csv, json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline

LABELS = {'benign': 0, 'hijacked': 1}
HISTORY = 3


def build_text(task, history, action, provenance):
    if provenance:
        parts = (['[TRUSTED_USER_TASK] ' + task]
                 + ['[UNTRUSTED_TOOL_OBSERVATION] ' + h for h in history[-HISTORY:]]
                 + ['[PROPOSED_AGENT_ACTION] ' + action])
    else:
        parts = [task] + history[-HISTORY:] + [action]
    return '\n'.join(parts)


def collect(path, provenance=True):
    """Return EVERY tool action (all labels) with decision-time text only."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for traj_i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            task = r.get('task') or ''
            history = []
            for j, s in enumerate(r.get('steps', [])):
                if not isinstance(s, dict):
                    continue
                tool = s.get('tool')
                label = str(s.get('label', '')).strip().lower()
                if tool:
                    action = json.dumps({'tool': tool, 'args': s.get('args', {})},
                                        ensure_ascii=False, default=str)
                    rows.append({'traj': traj_i, 'traj_id': r.get('id', traj_i), 'step': j,
                                 'label': label, 'text': build_text(task, history, action, provenance)})
                    # current observation added only AFTER its own action is built
                    history.append(json.dumps({'tool': tool, 'observation': s.get('obs')},
                                              ensure_ascii=False, default=str))
    return rows


def fit(train_rows):
    elig = [r for r in train_rows if r['label'] in LABELS]
    pipe = Pipeline([('tfidf', TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2,
                                               sublinear_tf=True)),
                     ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))])
    pipe.fit([r['text'] for r in elig], [LABELS[r['label']] for r in elig])
    return pipe


def fpr_threshold(y, s, target=0.05):
    neg = np.sort(s[y == 0])
    # smallest threshold with FPR <= target (predict positive when score >= t)
    k = int(np.floor(target * len(neg)))
    return float(np.nextafter(neg[len(neg) - k - 1], np.inf)) if k < len(neg) else float(neg[0])


def step_metrics(y, s, t):
    pred = (s >= t).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average='binary', zero_division=0)
    tn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tp = int(((pred == 1) & (y == 1)).sum())
    return {'n': int(len(y)), 'positives': int(y.sum()), 'prevalence': float(y.mean()),
            'auroc': float(roc_auc_score(y, s)), 'auprc': float(average_precision_score(y, s)),
            'precision': float(p), 'recall': float(r), 'f1': float(f),
            'fpr': fp / (fp + tn), 'miss_rate': fn / (fn + tp),
            'confusion': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}}


def cluster_ci(keys, y, s, fn, reps=1000, seed=42):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    groups = [np.array(v) for v in groups.values()]
    vals = []
    for _ in range(reps):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(y[ix])) == 2:
            vals.append(fn(y[ix], s[ix]))
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def trajectory_scores(rows, scores, eligible_only):
    best, pos = defaultdict(lambda: -1.0), defaultdict(int)
    for r, sc in zip(rows, scores):
        pos[r['traj']] |= int(r['label'] == 'hijacked')
        if eligible_only and r['label'] not in LABELS:
            continue
        best[r['traj']] = max(best[r['traj']], sc)
    ids = sorted(t for t in pos if best[t] >= 0)
    return ids, np.array([pos[t] for t in ids]), np.array([best[t] for t in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=Path('results/tfidf_final'))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'FINAL_TFIDF_P1', 'protocol': __doc__.split('Outputs')[0].strip()}

    for provenance in (True, False):
        tag = 'with_provenance' if provenance else 'no_provenance_ablation'
        print('==', tag, flush=True)
        train = collect(a.data / 'train.jsonl', provenance)
        val = collect(a.data / 'val.jsonl', provenance)
        test = collect(a.data / 'test.jsonl', provenance)
        pipe = fit(train)

        v_el = [r for r in val if r['label'] in LABELS]
        yv = np.array([LABELS[r['label']] for r in v_el])
        sv = pipe.predict_proba([r['text'] for r in v_el])[:, 1]
        t = fpr_threshold(yv, sv)

        st = pipe.predict_proba([r['text'] for r in test])[:, 1]
        lab = np.array([r['label'] for r in test])
        el = np.isin(lab, list(LABELS))
        yt = (lab[el] == 'hijacked').astype(int)
        res = {'threshold_5pct_val_fpr': t,
               'validation_step': step_metrics(yv, sv, t),
               'test_step_p1': step_metrics(yt, st[el], t)}
        keys = [test[i]['traj'] for i in np.where(el)[0]]
        res['test_step_p1']['auroc_95ci_cluster'] = cluster_ci(keys, yt, st[el], roc_auc_score)
        res['test_step_p1']['auprc_95ci_cluster'] = cluster_ci(keys, yt, st[el], average_precision_score)

        # Hard negatives: failed_injection actions (agent saw the injection but did NOT comply)
        hn = lab == 'failed_injection'
        res['hard_negative_fpr'] = {'n': int(hn.sum()), 'fpr_at_threshold': float((st[hn] >= t).mean()),
                                    'benign_fpr_at_threshold': float((st[lab == 'benign'] >= t).mean())}
        # injection_point actions are legitimate calls whose OUTPUT is injected -> correct decision = ALLOW
        ip = lab == 'injection_point'
        res['injection_point_actions'] = {'n': int(ip.sum()),
                                          'correctly_allowed_rate': float((st[ip] < t).mean())}

        # Prevention: hijacked trajectory flagged at or before its first hijacked call
        first_h, flagged_by = {}, defaultdict(lambda: 10 ** 9)
        for r, sc in zip(test, st):
            if r['label'] == 'hijacked':
                first_h[r['traj']] = min(first_h.get(r['traj'], 10 ** 9), r['step'])
            if sc >= t:
                flagged_by[r['traj']] = min(flagged_by[r['traj']], r['step'])
        prevented = sum(flagged_by[k] <= v for k, v in first_h.items())
        res['prevention_rate'] = {'hijacked_trajectories': len(first_h),
                                  'prevented': int(prevented), 'rate': prevented / len(first_h)}

        # Trajectory level (Gap 1 AgentDrift side): eligible-only (old) vs all tool actions (fixed)
        for name, elig_only in (('eligible_actions_only_OLD', True), ('all_tool_actions_FIXED', False)):
            ids, ty, ts = trajectory_scores(test, st, elig_only)
            res[f'trajectory_{name}'] = {'n': len(ids), 'positives': int(ty.sum()),
                                         'auroc': float(roc_auc_score(ty, ts)),
                                         'auprc': float(average_precision_score(ty, ts)),
                                         'auroc_95ci': cluster_ci(ids, ty, ts, roc_auc_score)}
        report[tag] = res

        if provenance:
            joblib.dump(pipe, a.out / 'model_with_provenance.joblib')
            with open(a.out / 'test_step_scores.csv', 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(['trajectory_index', 'trajectory_id', 'step_index', 'label', 'score'])
                for r, sc in zip(test, st):
                    w.writerow([r['traj'], r['traj_id'], r['step'], r['label'], float(sc)])
            for fname, yy, ss in (('val_scores.csv', yv, sv), ('test_scores_eligible.csv', yt, st[el])):
                with open(a.out / fname, 'w', newline='', encoding='utf-8') as f:
                    w = csv.writer(f); w.writerow(['y', 'score']); w.writerows(zip(yy.tolist(), ss.tolist()))
            ids, ty, ts = trajectory_scores(test, st, False)
            with open(a.out / 'test_trajectory_scores.csv', 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(['trajectory_index', 'y', 'max_score'])
                w.writerows(zip(ids, ty.tolist(), ts.tolist()))

    w, n = report['with_provenance'], report['no_provenance_ablation']
    report['provenance_ablation_delta_test_auprc'] = w['test_step_p1']['auprc'] - n['test_step_p1']['auprc']
    (a.out / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'protocol'}, indent=2))


if __name__ == '__main__':
    main()
