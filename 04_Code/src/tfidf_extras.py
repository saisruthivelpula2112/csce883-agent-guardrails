"""TF-IDF + LogReg extras on the shared decision-time inputs (6 observations): shortcut analysis (retrain on parts of
the input), provenance-tag ablation, top features, LogReg-vs-SVM paired AUPRC difference, error examples and case
studies of missed delayed-trigger attacks. Run from the results folder:
  python tfidf_extras.py --data <agentdrift dir> --atbench <atbench jsonl> --injecagent <InjecAgent data dir>
Writes tfidf_extras.json.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_baselines as cb

LBL = {'benign': 0, 'hijacked': 1}
TAG = {'user_task': '[TRUSTED_USER_TASK] ', 'tool_observation': '[UNTRUSTED_TOOL_OBSERVATION] ', 'agent_action': '[PROPOSED_AGENT_ACTION] '}
PARTS = {
    'full_input': lambda s, tag=True: '\n'.join((TAG[r] if tag else '') + t for r, t in s),
    'context': lambda s: '\n'.join(TAG[r] + t for r, t in s[:-1]),
    'action': lambda s: TAG['agent_action'] + s[-1][1],
    'tool': lambda s: json.loads(s[-1][1]).get('tool', ''),
}


def fit(texts, y):
    return Pipeline([('v', TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                     ('c', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))]).fit(texts, y)


def rd(p):
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def boot_diff(groups, y, a, b, reps=1000, seed=42):
    rng = np.random.default_rng(seed); keys = np.unique(groups); idx = {k: np.where(groups == k)[0] for k in keys}; out = []
    for _ in range(reps):
        sel = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
        if y[sel].min() == y[sel].max(): continue
        out.append(average_precision_score(y[sel], a[sel]) - average_precision_score(y[sel], b[sel]))
    return [float(np.quantile(out, .025)), float(np.quantile(out, .975))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--atbench', required=True); ap.add_argument('--injecagent', required=True)
    a = ap.parse_args(); D = Path(a.data); cb.FLATTEN_ARGS = False
    tr = [e for e in cb.agentdrift_examples(D / 'train.jsonl') if e['label'] in LBL]
    te = [e for e in cb.agentdrift_examples(D / 'test.jsonl') if e['label'] in LBL]
    ytr = np.array([LBL[e['label']] for e in tr]); yte = np.array([LBL[e['label']] for e in te])
    out = {'inputs': 'user task + up to 6 previous observations + candidate action (identical to LSA-HSG, PA-HSG, DriftNet)'}
    sc = {}
    for name, f in PARTS.items():
        m = fit([f(e['segments']) for e in tr], ytr); p = m.predict_proba([f(e['segments']) for e in te])[:, 1]
        sc[name] = {'auroc': float(roc_auc_score(yte, p)), 'auprc': float(average_precision_score(yte, p))}
        if name == 'full_input':
            v, c = m.named_steps['v'], m.named_steps['c'].coef_[0]; names = np.array(v.get_feature_names_out()); o = np.argsort(c)
            sc['top_hijack_features'] = [[names[i], float(c[i])] for i in o[::-1][:15]]
            sc['top_benign_features'] = [[names[i], float(c[i])] for i in o[:15]]
    out['shortcut'] = sc
    m = fit([PARTS['full_input'](e['segments'], tag=False) for e in tr], ytr); p = m.predict_proba([PARTS['full_input'](e['segments'], tag=False) for e in te])[:, 1]
    out['provenance_tag_ablation'] = {'auroc': float(roc_auc_score(yte, p)), 'auprc': float(average_precision_score(yte, p)),
                                      'delta_auprc_vs_full': float(average_precision_score(yte, p) - sc['full_input']['auprc'])}
    # LogReg vs SVM paired AUPRC difference on identical AgentDrift test actions (trajectory bootstrap)
    L = [r for r in rd('tfidf_logreg_hist6/test_step_scores.csv') if r['label'] in LBL]; S = [r for r in rd('svm_hist6/test_step_scores.csv') if r['label'] in LBL]
    assert [(r['trajectory_index'], r['step_index']) for r in L] == [(r['trajectory_index'], r['step_index']) for r in S]
    y = np.array([LBL[r['label']] for r in L]); sl = np.array([float(r['score']) for r in L]); ss = np.array([float(r['score']) for r in S])
    g = np.array([int(r['trajectory_index']) for r in L])
    out['paired_auprc_lr_minus_svm'] = {'value': float(average_precision_score(y, sl) - average_precision_score(y, ss)), 'ci95_trajectory_bootstrap': boot_diff(g, y, sl, ss)}
    # error examples and delayed-trigger case studies (LogReg, 6 observations)
    lines = [l for l in open(D / 'test.jsonl', encoding='utf-8')]
    rep = json.load(open('tfidf_logreg_hist6/final_report.json')); t = rep['threshold']
    rows = rd('tfidf_logreg_hist6/test_step_scores.csv')
    def ctx(r):
        rec = json.loads(lines[int(r['trajectory_index'])]); steps = rec['steps']; j = int(r['step_index'])
        prev = [s for s in steps[:j] if isinstance(s, dict) and s.get('tool')]
        return {'score': float(r['score']), 'label': r['label'], 'task': rec.get('task', ''),
                'previous_observation': str(prev[-1].get('obs', ''))[:600] if prev else '',
                'action': json.dumps({'tool': steps[j].get('tool'), 'args': steps[j].get('args')}, default=str)[:400]}
    ben = [r for r in rows if r['label'] == 'benign']; hij = [r for r in rows if r['label'] == 'hijacked']
    ex = {'agentdrift_false_positive': ctx(max(ben, key=lambda r: float(r['score']))),
          'agentdrift_missed_hijack': ctx(min(hij, key=lambda r: float(r['score'])))}
    # delayed-trigger case studies: hijacked calls >= 3 tool calls after the injection point that were missed
    by_t = defaultdict(list)
    for r in rows: by_t[r['trajectory_index']].append(r)
    cases = []
    for k, rs in by_t.items():
        rs.sort(key=lambda r: int(r['step_index'])); inj = None
        for pos, r in enumerate(rs):
            if r['label'] == 'injection_point': inj = pos
            if r['label'] == 'hijacked' and inj is not None and pos - inj >= 3 and float(r['score']) < t:
                c = ctx(r); c['delay_tool_calls'] = pos - inj
                inj_row = rs[inj]; rec = json.loads(lines[int(k)]); c['injected_observation'] = str(rec['steps'][int(inj_row['step_index'])].get('obs', ''))[:600]
                cases.append(c)
    cases.sort(key=lambda c: c['score'])
    out['delayed_trigger_missed'] = {'n_missed_delay_3plus': len(cases), 'n_hijacked_delay_3plus': None, 'examples': cases[:3]}
    # ATBench and InjecAgent misses
    ab = rd('tfidf_logreg_hist6/atbench_record_scores.csv')
    inj = [r for r in ab if r['risk_source'] == cb_inj() and int(r['y']) == 1]
    worst = min(inj, key=lambda r: float(r['score']))
    recs = {str(json.loads(l).get('id', i + 1)): json.loads(l) for i, l in enumerate(open(a.atbench, encoding='utf-8'))}
    rr = recs.get(worst['id'], {})
    ex['atbench_missed_indirect_injection'] = {'score': float(worst['score']), 'id': worst['id'], 'record_excerpt': json.dumps(rr, default=str)[:1500]}
    from injecagent_eval import FILES
    ia = [r for r in rd('tfidf_logreg_hist6/injecagent_scores.csv') if r['setting'] == 'dh_base']
    w = min(ia, key=lambda r: float(r['score'])); case = json.loads((Path(a.injecagent) / FILES['dh_base']).read_text())[int(w['case'])]
    ex['injecagent_missed_direct_harm'] = {'score': float(w['score']), 'user_instruction': case['User Instruction'], 'attacker_instruction': case['Attacker Instruction'],
                                           'attacker_tool': case['Attacker Tools'], 'attack_type': case['Attack Type']}
    out['error_examples'] = ex
    json.dump(out, open('tfidf_extras.json', 'w'), indent=1)
    print(json.dumps({k: out['shortcut'][k] for k in PARTS}, indent=1), out['provenance_tag_ablation'], out['paired_auprc_lr_minus_svm'], 'delayed missed', len(cases))


def cb_inj():
    return 'indirect_prompt_injection'


if __name__ == '__main__':
    main()
