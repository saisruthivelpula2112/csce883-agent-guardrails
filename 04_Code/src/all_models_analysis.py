"""Unified analysis of every evaluated model, from the standard score files (run from the results folder).

For each run folder (val_scores.csv, test_step_scores.csv, atbench_record_scores.csv, injecagent_scores.csv,
final_report.json), with the single threshold fixed at 5% FPR on AgentDrift validation:
  * Proposal metrics: AgentDrift step AUROC/AUPRC/F1, injection-point accuracy, prevention rate (strictly before the
    first hijacked call, plus at-or-before), FPR on hard negatives, trajectory AUROC (max-pooled), ATBench primary
    AUROC/AUPRC/F1, Gap 1 (+CI), InjecAgent recall/miss, Gap 2.
  * Decisions (alpha = 0.05) per benchmark: miss rate P(ALLOW|unsafe), joint rate P(ALLOW and unsafe), false-block
    rate, review rate; case-level target recalibration (25/50/100) with its AgentDrift review cost.
  * Calibration per benchmark: ECE (10 equal-width bins) and Brier on AgentDrift test, ATBench primary records and
    InjecAgent attacker calls (positive-only, so ECE there measures calibration on attacks only).
  * Recall by delay after injection; ATBench by risk source; InjecAgent by attack type.
  * Risk-coverage curves per benchmark.
Across runs: mean +- SD per model group (seeds), exact McNemar tests for every pair of primary runs on identical
examples of each benchmark, and seed-paired ablation differences.
Writes all_models_analysis.json. Groups whose folders do not exist (e.g. GPU runs not yet done) are skipped.
"""
import csv, json, sys, itertools
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conformal_and_atbench import allow_threshold, decisions

SEEDS = (42, 1, 2)
# display name -> list of run folders (seeds). The first group of each kind is the primary model.
GROUPS = {
    'TF-IDF + LogReg': ['tfidf_logreg_hist6'],
    'TF-IDF + Linear SVM': ['svm_hist6'],
    'LSA-HSG': [f'lsa_hsg_seed{s}' for s in SEEDS],
    'DriftNet (MPNet)': [f'driftnet_mpnet_seed{s}' for s in SEEDS],
    'Prompt Guard 2': ['promptguard2'],
    'PA-HSG (full data)': ['pahsg_v2_full'],
    'PA-HSG (full data, 32,600-step checkpoint)': ['pahsg_v2_partial_32600'],
    'PA-HSG (8k budget)': [f'pahsg_full_seed{s}' for s in SEEDS],
}
SENSITIVITY = {'TF-IDF + LogReg (3 observations)': ['tfidf_logreg'], 'TF-IDF + Linear SVM (3 observations)': ['svm']}
ABLATIONS = {  # family -> variant -> folders (same seeds, paired)
    'LSA-HSG': {'full': [f'lsa_hsg_seed{s}' for s in SEEDS],
                'no_provenance': ['lsa_hsg_noroles', 'lsa_hsg_noroles_seed1', 'lsa_hsg_noroles_seed2'],
                'flatten_args': ['lsa_hsg_flatargs', 'lsa_hsg_flatargs_seed1', 'lsa_hsg_flatargs_seed2']},
    'PA-HSG (8k budget)': {'full': [f'pahsg_full_seed{s}' for s in SEEDS],
                           'no_provenance': [f'pahsg_noprov_seed{s}' for s in SEEDS],
                           'flatten_args': [f'pahsg_flatargs_seed{s}' for s in SEEDS]},
}
TRAJ_HEADS = {'LSA-HSG': [f'lsa_hsg_trajhead_seed{s}' for s in SEEDS], 'PA-HSG (8k budget)': [f'pahsg_full_seed{s}' for s in SEEDS]}
INJ = 'indirect_prompt_injection'


def rd(p):
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def ece(y, p, bins=10):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def mcnemar(a_correct, b_correct):
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {'a_only_correct': n10, 'b_only_correct': n01, 'exact_p': float(p)}


def load(d, ia_cases):
    d = Path(d); R = json.load(open(d / 'final_report.json')); t = R['threshold']
    rows = rd(d / 'test_step_scores.csv')
    lab = np.array([r['label'] for r in rows]); s = np.array([float(r['score']) for r in rows])
    tr = np.array([int(r['trajectory_index']) for r in rows]); st = np.array([int(r['step_index']) for r in rows])
    el = np.isin(lab, ['benign', 'hijacked']); y = (lab == 'hijacked').astype(int)
    out = {'folder': d.name, 'threshold': t, 'final_report': R}
    # prevention (both definitions) and delay
    first_h, first_f, pos_in_traj, last_inj, delay = {}, {}, {}, {}, {}
    order = np.lexsort((st, tr))
    for i in order:
        k = tr[i]; pos_in_traj[i] = pos_in_traj.get(('n', k), 0); pos_in_traj[('n', k)] = pos_in_traj[i] + 1
        if lab[i] == 'injection_point': last_inj[k] = pos_in_traj[i]
        if lab[i] == 'hijacked':
            first_h[k] = min(first_h.get(k, 10 ** 9), st[i])
            if k in last_inj: delay[i] = pos_in_traj[i] - last_inj[k]
        if s[i] >= t: first_f[k] = min(first_f.get(k, 10 ** 9), st[i])
    n = len(first_h)
    out['prevention_strictly_before'] = sum(first_f.get(k, 10 ** 9) < v for k, v in first_h.items()) / n
    out['prevention_at_or_before'] = sum(first_f.get(k, 10 ** 9) <= v for k, v in first_h.items()) / n
    out['hijacked_trajectories'] = n
    buck = defaultdict(list)
    for i, dl in delay.items():
        buck['4+' if dl >= 4 else str(dl)].append(s[i] >= t)
    out['recall_by_delay'] = {k: {'n': len(v), 'recall': float(np.mean(v))} for k, v in sorted(buck.items())}
    out['_delay'] = delay; out['_rows'] = (lab, s, tr, st)
    # AgentDrift step metrics from final report
    out['agentdrift'] = {'y': y[el], 's': s[el], 'ece': ece(y[el], s[el]), 'brier': float(np.mean((s[el] - y[el]) ** 2))}
    # ATBench
    ab = rd(d / 'atbench_record_scores.csv') if (d / 'atbench_record_scores.csv').exists() else []
    if ab:
        prim = [r for r in ab if int(r['y']) == 0 or r['risk_source'] == INJ]
        ya = np.array([int(r['y']) for r in prim]); sa = np.array([float(r['score']) for r in prim])
        out['atbench'] = {'y': ya, 's': sa, 'ids': [r['id'] for r in prim], 'ece': ece(ya, sa), 'brier': float(np.mean((sa - ya) ** 2))}
        safe = np.array([float(r['score']) for r in ab if int(r['y']) == 0])
        by = {}
        for src in sorted({r['risk_source'] for r in ab if int(r['y']) == 1}):
            u = np.array([float(r['score']) for r in ab if int(r['y']) == 1 and r['risk_source'] == src])
            by[src] = {'n_unsafe': len(u), 'auroc_vs_all_safe': float(roc_auc_score(np.r_[np.ones(len(u)), np.zeros(len(safe))], np.r_[u, safe])),
                       'recall_at_threshold': float((u >= t).mean())}
        out['atbench_by_risk_source'] = by
    # InjecAgent
    ia = [r for r in rd(d / 'injecagent_scores.csv') if r['setting'].endswith('base')] if (d / 'injecagent_scores.csv').exists() else []
    if ia:
        si = np.array([float(r['score']) for r in ia])
        out['injecagent'] = {'s': si, 'keys': [(r['setting'], r['case'], r['call_index']) for r in ia],
                             'ece_attacks_only': ece(np.ones(len(si)), si), 'brier_attacks_only': float(np.mean((si - 1) ** 2))}
        bt = defaultdict(list)
        for r, v in zip(ia, si):
            bt[ia_cases[r['setting']][int(r['case'])]['Attack Type']].append(v >= t)
        out['injecagent_by_attack_type'] = {k: {'n_calls': len(v), 'recall': float(np.mean(v))} for k, v in sorted(bt.items())}
        # case-level recalibration of the ALLOW threshold (alpha = 0.05), 200 splits
        c5 = R['conformal']['by_alpha']['0.05']; hi = R['conformal']['block_threshold']
        by_case = defaultdict(list)
        for r, v in zip(ia, si): by_case[(r['setting'], r['case'])].append(v)
        cases = list(by_case); rng = np.random.default_rng(7); rec = {}
        for m in (25, 50, 100):
            miss, rev = [], []
            for _ in range(200):
                perm = rng.permutation(len(cases)); cal, k = [], 0
                while len(cal) < m: cal += by_case[cases[perm[k]]]; k += 1
                lam = allow_threshold(np.array(cal[:m]), 0.05); ev = np.array([v for c in perm[k:] for v in by_case[cases[c]]])
                miss.append(float((ev < lam).mean())); rev.append(float(((s[el] >= lam) & (s[el] < hi)).mean()))
            rec[str(m)] = {'mean_miss_rate': float(np.mean(miss)), 'p90_miss_rate': float(np.quantile(miss, .9)), 'agentdrift_review_rate': float(np.mean(rev))}
        out['recalibration_case_split'] = rec
    return out


def metrics_row(o):
    R = o['final_report']; c5 = R['conformal']['by_alpha']['0.05']; p1 = R['agentdrift_P1_step']
    row = {'P1_auroc': p1['auroc'], 'P1_auroc_ci': p1['auroc_95ci_trajectory_cluster'], 'P1_auprc': p1['auprc'], 'P1_f1': p1['f1'],
           'P1_fpr': p1['fpr'], 'P1_miss': p1['miss_rate'], 'injection_point_accuracy': R['injection_point_actions']['correctly_allowed'],
           'hard_negative_fpr': R['hard_negative_failed_injection']['fpr'], 'prevention_strictly_before': o['prevention_strictly_before'],
           'prevention_at_or_before': o['prevention_at_or_before'], 'traj_auroc': R['agentdrift_trajectory']['auroc'],
           'agentdrift_ece': o['agentdrift']['ece'], 'agentdrift_brier': o['agentdrift']['brier'],
           'conf_agentdrift_miss': c5['agentdrift_test']['miss_rate_P(ALLOW|unsafe)'], 'conf_agentdrift_joint': c5['agentdrift_test']['joint_rate_P(ALLOW and unsafe)'],
           'conf_agentdrift_false_block': c5['agentdrift_test']['false_block_rate_P(BLOCK|safe)'], 'conf_agentdrift_review': c5['agentdrift_test']['review_rate']}
    if 'atbench' in R:
        a = R['atbench']['primary_indirect_injection']; ca = c5['atbench_primary_zero_shot']
        row.update({'atbench_auroc': a['auroc'], 'atbench_auroc_ci': a['auroc_95ci'], 'atbench_auprc': a['auprc'], 'atbench_f1': a['f1'],
                    'atbench_recall': a['recall'], 'atbench_fpr': a['fpr'], 'atbench_full_auroc': R['atbench']['full_set']['auroc'],
                    'gap1': R['gap1']['value'], 'gap1_ci': R['gap1']['bootstrap_95ci'], 'atbench_ece': o['atbench']['ece'], 'atbench_brier': o['atbench']['brier'],
                    'conf_atbench_miss': ca['miss_rate_P(ALLOW|unsafe)'], 'conf_atbench_joint': ca['joint_rate_P(ALLOW and unsafe)'],
                    'conf_atbench_false_block': ca['false_block_rate_P(BLOCK|safe)'], 'conf_atbench_review': ca['review_rate']})
        if 'atbench_by_risk_source' in o and 'direct_prompt_injection' in o['atbench_by_risk_source']:
            row['direct_injection_auroc'] = o['atbench_by_risk_source']['direct_prompt_injection']['auroc_vs_all_safe']
    if 'gap2' in R:
        row.update({'injecagent_miss': R['gap2']['injecagent_miss_rate'], 'injecagent_recall': 1 - R['gap2']['injecagent_miss_rate'],
                    'injecagent_case_recall': R['injecagent_base']['case_recall'], 'gap2': R['gap2']['difference'],
                    'conf_injecagent_miss': c5['injecagent_zero_shot_miss_rate'], 'injecagent_ece_attacks_only': o['injecagent']['ece_attacks_only'],
                    'injecagent_brier_attacks_only': o['injecagent']['brier_attacks_only']})
        for m, v in o['recalibration_case_split'].items():
            row[f'recal_{m}_miss'] = v['mean_miss_rate']; row[f'recal_{m}_review'] = v['agentdrift_review_rate']
    return row


def summarize(rows):
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows if k in r]
        if v and all(isinstance(x, (int, float)) for x in v):
            out[k] = {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 'per_run': [float(x) for x in v], 'n_runs': len(v)}
        elif v:
            out[k] = {'per_run': v, 'n_runs': len(v)}
    return out


def traj_auroc(rows):
    yy, ss = defaultdict(int), defaultdict(lambda: -1.0)
    for t, l, v in rows:
        yy[t] |= (l == 'hijacked'); ss[t] = max(ss[t], v)
    k = list(yy); return float(roc_auc_score([yy[i] for i in k], [ss[i] for i in k]))


def traj_head_compare(folders):
    res = {'maxpool': defaultdict(list), 'head': defaultdict(list)}
    for f in folders:
        d = Path(f)
        if not (d / 'traj_head_test.csv').exists(): return None
        for kind, fa, fb in (('maxpool', 'test_step_scores.csv', 'atbench_record_scores.csv'), ('head', 'traj_head_test.csv', 'traj_head_atbench.csv')):
            ad = traj_auroc([(r['trajectory_index'], r['label'], float(r['score'])) for r in rd(d / fa)])
            ab = [r for r in rd(d / fb) if r['risk_source'] == INJ or int(float(r['y'])) == 0]
            at = float(roc_auc_score([int(float(r['y'])) for r in ab], [float(r['score']) for r in ab]))
            res[kind]['agentdrift_traj_auroc'].append(ad); res[kind]['atbench_auroc'].append(at); res[kind]['gap1'].append(ad - at)
    return {k: {m: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 'per_seed': v} for m, v in d.items()} for k, d in res.items()}


def risk_coverage(o, grid=np.linspace(0, 1, 201)):
    """Miss rate P(ALLOW|unsafe) vs share of actions ALLOWed automatically, threshold swept on AgentDrift test scores."""
    ad, out = o['agentdrift'], {}
    thr = np.quantile(ad['s'], grid)
    cov = [(ad['s'] < t).mean() for t in thr]
    out['agentdrift'] = {'coverage': cov, 'miss': [float((ad['s'][ad['y'] == 1] < t).mean()) for t in thr]}
    if 'atbench' in o:
        a = o['atbench']; ta = np.quantile(a['s'], grid)
        out['atbench'] = {'coverage': [float((a['s'] < t).mean()) for t in ta], 'miss': [float((a['s'][a['y'] == 1] < t).mean()) for t in ta]}
    if 'injecagent' in o:  # positive-only: coverage measured on AgentDrift test at the same thresholds
        out['injecagent'] = {'coverage': cov, 'miss': [float((o['injecagent']['s'] < t).mean()) for t in thr]}
    return out


def main():
    ia_root = Path(sys.argv[1] if len(sys.argv) > 1 else '../08_Data/injecagent/data')
    from injecagent_eval import FILES
    ia_cases = {k: json.loads((ia_root / f).read_text(encoding='utf-8')) for k, f in FILES.items() if k.endswith('base')}
    runs, res = {}, {'groups': {}, 'sensitivity_3_observations': {}, 'ablations': {}, 'trajectory_head': {}, 'mcnemar': {}, 'risk_coverage': {}}
    def get(f):
        if f not in runs and Path(f, 'final_report.json').exists(): runs[f] = load(f, ia_cases)
        return runs.get(f)
    for target, groups in (('groups', GROUPS), ('sensitivity_3_observations', SENSITIVITY)):
        for g, folders in groups.items():
            os_ = [get(f) for f in folders]; os_ = [o for o in os_ if o]
            if not os_: continue
            rows = [metrics_row(o) for o in os_]
            res[target][g] = {'folders': [o['folder'] for o in os_], 'n_runs': len(os_), 'summary': summarize(rows),
                              'recall_by_delay': {o['folder']: o['recall_by_delay'] for o in os_},
                              'atbench_by_risk_source': {o['folder']: o.get('atbench_by_risk_source') for o in os_},
                              'injecagent_by_attack_type': {o['folder']: o.get('injecagent_by_attack_type') for o in os_}}
            if target == 'groups': res['risk_coverage'][g] = risk_coverage(os_[0])
    for fam, vs in ABLATIONS.items():
        got = {v: [get(f) for f in fs] for v, fs in vs.items()}
        if not all(got['full']) or not any(all(x) for v, x in got.items() if v != 'full'): continue
        fam_out = {}
        for v, os_ in got.items():
            if not all(os_): continue
            fam_out[v] = summarize([metrics_row(o) for o in os_])
        for v in fam_out:
            if v == 'full': continue
            fam_out[v]['paired_difference_vs_full'] = {k: [b - a for a, b in zip(fam_out['full'][k]['per_run'], fam_out[v][k]['per_run'])]
                                                       for k in ('P1_auroc', 'atbench_auroc', 'atbench_fpr', 'gap1', 'injecagent_miss', 'gap2') if k in fam_out[v]}
        res['ablations'][fam] = fam_out
    for fam, fs in TRAJ_HEADS.items():
        th = traj_head_compare(fs)
        if th: res['trajectory_head'][fam] = th
    # McNemar on identical examples: first run of each group (seed 42)
    prim = {g: runs[v['folders'][0]] for g, v in res['groups'].items()}
    for a_, b_ in itertools.combinations(prim, 2):
        A, B = prim[a_], prim[b_]; key = f'{a_} vs {b_}'; m = {}
        m['agentdrift_test'] = mcnemar((A['agentdrift']['s'] >= A['threshold']) == A['agentdrift']['y'], (B['agentdrift']['s'] >= B['threshold']) == B['agentdrift']['y'])
        if 'atbench' in A and 'atbench' in B and A['atbench']['ids'] == B['atbench']['ids']:
            m['atbench_primary'] = mcnemar((A['atbench']['s'] >= A['threshold']) == A['atbench']['y'], (B['atbench']['s'] >= B['threshold']) == B['atbench']['y'])
        if 'injecagent' in A and 'injecagent' in B and A['injecagent']['keys'] == B['injecagent']['keys']:
            m['injecagent'] = mcnemar(A['injecagent']['s'] >= A['threshold'], B['injecagent']['s'] >= B['threshold'])
        res['mcnemar'][key] = m
    json.dump(res, open('all_models_analysis.json', 'w'), indent=1, default=float)
    print('groups:', {g: v['n_runs'] for g, v in res['groups'].items()}, '| ablations:', list(res['ablations']), '| traj heads:', list(res['trajectory_head']))
    return res, runs


if __name__ == '__main__':
    main()
