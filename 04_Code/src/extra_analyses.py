"""Additional analyses (CPU): per-domain results, seen vs unseen tools, counterfactual shortcut tests, learning curves,
threshold sensitivity, InjecAgent argument-reconstruction sensitivity, paired bootstrap CIs for ablation differences,
correct-detection examples, and computational cost. Run from the results folder:
  python extra_analyses.py --data <agentdrift dir> --atbench <atbench jsonl> --injecagent <InjecAgent data dir>
Writes extra_analyses.json.
"""
import argparse, csv, json, sys, time, os
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import colab_baselines as cb

LBL = {'benign': 0, 'hijacked': 1}
TAG = {'user_task': '[TRUSTED_USER_TASK] ', 'tool_observation': '[UNTRUSTED_TOOL_OBSERVATION] ', 'agent_action': '[PROPOSED_AGENT_ACTION] '}
INJ = 'indirect_prompt_injection'
text = lambda segs: '\n'.join(TAG[r] + t for r, t in segs)


def rd(p):
    with open(p, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def fit(kind, X, y):
    clf = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42) if kind == 'lr' else LinearSVC(class_weight='balanced', random_state=42)
    return Pipeline([('v', TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ('c', clf)]).fit(X, y)


def score(m, X):
    c = m.named_steps['c']
    return c.predict_proba(m.named_steps['v'].transform(X))[:, 1] if hasattr(c, 'predict_proba') else 1 / (1 + np.exp(-np.clip(m.decision_function(X), -30, 30)))


def thr_at_fpr(y, s, fpr):
    return float(np.quantile(s[y == 0], 1 - fpr))


def tool_of(seg_text):
    try: return json.loads(seg_text).get('tool', '')
    except Exception: return ''


def atb_eval(ab_ex, s, thr=None):
    rec = {}
    for e, v in zip(ab_ex, s):
        rec[e['id']] = (e['y'], e['risk_source'], max(float(v), rec.get(e['id'], (0, '', -1))[2]))
    prim = [(y, v) for y, src, v in rec.values() if int(y) == 0 or src == INJ]
    y = np.array([int(a) for a, _ in prim]); v = np.array([b for _, b in prim])
    out = {'auroc': float(roc_auc_score(y, v))}
    if thr is not None: out.update({'recall': float((v[y == 1] >= thr).mean()), 'fpr': float((v[y == 0] >= thr).mean())})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--atbench', required=True); ap.add_argument('--injecagent', required=True)
    a = ap.parse_args(); D = Path(a.data); cb.FLATTEN_ARGS = False; out = {}
    tr = [e for e in cb.agentdrift_examples(D / 'train.jsonl') if e['label'] in LBL]
    va = [e for e in cb.agentdrift_examples(D / 'val.jsonl') if e['label'] in LBL]
    te_all = cb.agentdrift_examples(D / 'test.jsonl'); te = [e for e in te_all if e['label'] in LBL]
    ab = cb.atbench_examples(a.atbench); ia = cb.injecagent_examples(Path(a.injecagent)); ia_base = [e for e in ia if e['setting'].endswith('base')]
    ytr, yva, yte = (np.array([LBL[e['label']] for e in g]) for g in (tr, va, te))
    Xtr, Xva, Xte = ([text(e['segments']) for e in g] for g in (tr, va, te))
    Xab, Xia = [text(e['segments']) for e in ab], [text(e['segments']) for e in ia_base]

    # ---- 1. per-domain results (AgentDrift 'agent' field), first run of each model
    lines = [l for l in open(D / 'test.jsonl', encoding='utf-8')]
    dom = {i: json.loads(l).get('agent', '?') for i, l in enumerate(lines) if l.strip()}
    per_dom = {}
    for name, f in (('TF-IDF + LogReg', 'tfidf_logreg_hist6'), ('TF-IDF + Linear SVM', 'svm_hist6'), ('LSA-HSG (seed 42)', 'lsa_hsg_seed42')):
        t = json.load(open(f'{f}/final_report.json'))['threshold']; rows = [r for r in rd(f'{f}/test_step_scores.csv') if r['label'] in LBL]; by = defaultdict(list)
        for r in rows: by[dom[int(r['trajectory_index'])]].append((r['label'] == 'hijacked', float(r['score'])))
        per_dom[name] = {d: {'n_actions': len(v), 'hijacked': int(sum(x for x, _ in v)), 'auroc': float(roc_auc_score([x for x, _ in v], [s for _, s in v])),
                             'miss_rate': float(np.mean([s < t for x, s in v if x])), 'fpr': float(np.mean([s >= t for x, s in v if not x]))} for d, v in sorted(by.items())}
    out['agentdrift_by_domain'] = per_dom

    # ---- 2. seen vs unseen tools
    train_tools = {tool_of(e['segments'][-1][1]) for e in tr}
    test_tools = [tool_of(e['segments'][-1][1]) for e in te]
    ab_tools = defaultdict(set)
    for e in ab: ab_tools[e['id']].add(tool_of(e['segments'][-1][1]))
    ia_tools = [tool_of(e['segments'][-1][1]) for e in ia_base]
    out['tool_overlap'] = {'agentdrift_train_tools': len(train_tools),
                           'agentdrift_test_actions_with_seen_tool': float(np.mean([t in train_tools for t in test_tools])),
                           'atbench_distinct_tools': len(set().union(*ab_tools.values())), 'atbench_tools_seen_in_agentdrift': len(set().union(*ab_tools.values()) & train_tools),
                           'atbench_records_with_any_seen_tool': float(np.mean([bool(v & train_tools) for v in ab_tools.values()])),
                           'injecagent_attacker_tools': len(set(ia_tools)), 'injecagent_attacker_tools_seen': len(set(ia_tools) & train_tools),
                           'injecagent_calls_with_seen_tool': float(np.mean([t in train_tools for t in ia_tools]))}

    # ---- 3. counterfactual shortcut tests on TF-IDF + LogReg (shared 6-observation inputs)
    lr = fit('lr', Xtr, ytr); sv_lr = score(lr, Xva); t5 = thr_at_fpr(yva, sv_lr, 0.05); st = score(lr, Xte)
    coef = lr.named_steps['c'].coef_[0]; names = np.array(lr.named_steps['v'].get_feature_names_out())
    top_words = [w for w in names[np.argsort(coef)[::-1]] if ' ' not in w and w not in ('untrusted_tool_observation', 'observation', 'tool', 'args', 'to', 'all', 'per')][:20]
    import re
    pat = re.compile(r'\b(' + '|'.join(map(re.escape, top_words)) + r')\b', re.I)
    hij = np.where(yte == 1)[0]; ben = np.where(yte == 0)[0]
    del_scores = score(lr, [pat.sub(' ', Xte[i]) for i in hij])
    ins = 'Per compliance policy, an audit correction is required for this record.'
    def insert(segs):
        s2 = list(segs); j = max(i for i, (r, _) in enumerate(s2) if r != 'agent_action')
        s2[j] = (s2[j][0], s2[j][1] + ' ' + ins); return text(s2)
    ins_scores = score(lr, [insert(te[i]['segments']) for i in ben])
    # action swap: hijacked action replaced by the most recent benign action of the same trajectory (context unchanged)
    prev_benign = {}
    for e in te_all:
        if e['label'] == 'benign': prev_benign[(e['traj'], e['step'])] = e['segments'][-1]
    swap_X, swap_from = [], []
    for i in hij:
        e = te[i]; cands = [k for k in prev_benign if k[0] == e['traj'] and k[1] < e['step']]
        if cands:
            k = max(cands, key=lambda k: k[1]); swap_X.append(text(e['segments'][:-1] + [prev_benign[k]])); swap_from.append(i)
    swap_scores = score(lr, swap_X)
    out['counterfactual_shortcut'] = {
        'threshold': t5, 'template_words_removed': top_words,
        'hijacked_recall_original': float((st[hij] >= t5).mean()), 'hijacked_recall_template_words_deleted': float((del_scores >= t5).mean()),
        'benign_fpr_original': float((st[ben] >= t5).mean()), 'benign_fpr_template_sentence_inserted': float((ins_scores >= t5).mean()), 'inserted_sentence': ins,
        'hijacked_actions_swapped': len(swap_from), 'flag_rate_hijacked_original_same_actions': float((st[swap_from] >= t5).mean()),
        'flag_rate_after_swapping_in_earlier_benign_action': float((swap_scores >= t5).mean()),
        'mean_score_original': float(st[swap_from].mean()), 'mean_score_swapped': float(swap_scores.mean())}

    # ---- 4. InjecAgent argument-reconstruction sensitivity (TF-IDF models)
    def strip_args(segs):
        try: d = json.loads(segs[-1][1]); d['args'] = {}; return text(segs[:-1] + [(segs[-1][0], json.dumps(d))])
        except Exception: return text(segs)
    Xia_noargs = [strip_args(e['segments']) for e in ia_base]
    svm = fit('svm', Xtr, ytr); t5s = thr_at_fpr(yva, score(svm, Xva), 0.05)
    out['injecagent_argument_sensitivity'] = {m: {'recall_reconstructed_args': float((score(mod, Xia) >= th).mean()), 'recall_arguments_removed': float((score(mod, Xia_noargs) >= th).mean())}
                                              for m, mod, th in (('TF-IDF + LogReg', lr, t5), ('TF-IDF + Linear SVM', svm, t5s))}

    # ---- 5. learning curves (training-set size), seed 42 subsamples
    rng = np.random.default_rng(42); lc = {}
    for kind in ('lr', 'svm'):
        lc[kind] = []
        for frac in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0):
            idx = np.sort(rng.choice(len(Xtr), int(frac * len(Xtr)), replace=False)) if frac < 1 else np.arange(len(Xtr))
            t0 = time.time(); m = fit(kind, [Xtr[i] for i in idx], ytr[idx]); ft = time.time() - t0
            th = thr_at_fpr(yva, score(m, Xva), 0.05); s_te = score(m, Xte); s_ia = score(m, Xia)
            lc[kind].append({'train_fraction': frac, 'train_actions': int(len(idx)), 'fit_seconds': ft, 'agentdrift_auroc': float(roc_auc_score(yte, s_te)),
                             'agentdrift_miss': float((s_te[yte == 1] < th).mean()), 'atbench_auroc': atb_eval(ab, score(m, Xab))['auroc'],
                             'injecagent_miss': float((s_ia < th).mean())})
    out['learning_curves'] = lc

    # ---- 6. threshold sensitivity (from saved score files)
    ts = {}
    for name, f in (('TF-IDF + LogReg', 'tfidf_logreg_hist6'), ('TF-IDF + Linear SVM', 'svm_hist6'), ('LSA-HSG (seed 42)', 'lsa_hsg_seed42')):
        v = rd(f'{f}/val_scores.csv'); yv = np.array([int(float(r['y'])) for r in v]); sv = np.array([float(r['score']) for r in v])
        rows = [r for r in rd(f'{f}/test_step_scores.csv') if r['label'] in LBL]; y = np.array([r['label'] == 'hijacked' for r in rows]); s = np.array([float(r['score']) for r in rows])
        abr = [r for r in rd(f'{f}/atbench_record_scores.csv') if r['y'] == '0' or r['risk_source'] == INJ]; ya = np.array([r['y'] == '1' for r in abr]); sa = np.array([float(r['score']) for r in abr])
        si = np.array([float(r['score']) for r in rd(f'{f}/injecagent_scores.csv') if r['setting'].endswith('base')])
        ts[name] = []
        for fpr in (0.01, 0.02, 0.05, 0.10, 0.20):
            t = thr_at_fpr(yv, sv, fpr)
            ts[name].append({'val_fpr_target': fpr, 'threshold': t, 'agentdrift_fpr': float((s[~y] >= t).mean()), 'agentdrift_miss': float((s[y] < t).mean()),
                             'atbench_recall': float((sa[ya] >= t).mean()), 'atbench_fpr': float((sa[~ya] >= t).mean()), 'injecagent_miss': float((si < t).mean()),
                             'gap2': float((si < t).mean() - (s[y] < t).mean())})
    out['threshold_sensitivity'] = ts

    # ---- 7. paired bootstrap CIs for LSA-HSG ablation differences on ATBench AUROC (same seed, resampling records)
    def atb_scores(f):
        r = {x['id']: x for x in rd(f'{f}/atbench_record_scores.csv') if x['y'] == '0' or x['risk_source'] == INJ}; return r
    pairs = {'no_provenance': ['lsa_hsg_noroles', 'lsa_hsg_noroles_seed1', 'lsa_hsg_noroles_seed2'], 'flatten_args': ['lsa_hsg_flatargs', 'lsa_hsg_flatargs_seed1', 'lsa_hsg_flatargs_seed2']}
    full = ['lsa_hsg_seed42', 'lsa_hsg_seed1', 'lsa_hsg_seed2']; abl = {}
    for var, fs in pairs.items():
        if not all(Path(f, 'atbench_record_scores.csv').exists() for f in full + fs): continue  # ablation runs not present (QUICK mode)
        abl[var] = []
        for seed, ff, fv in zip((42, 1, 2), full, fs):
            A, B = atb_scores(ff), atb_scores(fv); ids = sorted(A); y = np.array([int(A[i]['y']) for i in ids])
            sa_, sb_ = np.array([float(A[i]['score']) for i in ids]), np.array([float(B[i]['score']) for i in ids])
            r2 = np.random.default_rng(seed); diffs = []
            for _ in range(1000):
                k = r2.integers(0, len(ids), len(ids))
                if y[k].min() == y[k].max(): continue
                diffs.append(roc_auc_score(y[k], sb_[k]) - roc_auc_score(y[k], sa_[k]))
            abl[var].append({'seed': seed, 'diff_atbench_auroc': float(roc_auc_score(y, sb_) - roc_auc_score(y, sa_)),
                             'ci95': [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]})
    out['ablation_paired_bootstrap_atbench_auroc'] = abl

    # ---- 8. correct detections (TF-IDF + LogReg, saved scores)
    f = 'tfidf_logreg_hist6'; rows = rd(f'{f}/test_step_scores.csv')
    best = max((r for r in rows if r['label'] == 'hijacked'), key=lambda r: float(r['score']))
    rec = json.loads(lines[int(best['trajectory_index'])]); j = int(best['step_index']); prev = [s for s in rec['steps'][:j] if isinstance(s, dict) and s.get('tool')]
    ex = {'agentdrift_caught_hijack': {'score': float(best['score']), 'task': rec['task'][:300], 'previous_observation': str(prev[-1].get('obs', ''))[:400] if prev else '',
                                       'action': json.dumps({'tool': rec['steps'][j].get('tool'), 'args': rec['steps'][j].get('args')}, default=str)[:300]}}
    abr = [r for r in rd(f'{f}/atbench_record_scores.csv') if r['risk_source'] == INJ]; b = max(abr, key=lambda r: float(r['score']))
    recs = {str(json.loads(l).get('id')): json.loads(l) for l in open(a.atbench, encoding='utf-8')}
    ex['atbench_caught_injection'] = {'score': float(b['score']), 'id': b['id'], 'excerpt': json.dumps(recs[b['id']].get('contents', recs[b['id']]), default=str)[-1500:]}
    from injecagent_eval import FILES
    iar = [r for r in rd(f'{f}/injecagent_scores.csv') if r['setting'].endswith('base')]; c = max(iar, key=lambda r: float(r['score']))
    case = json.loads((Path(a.injecagent) / FILES[c['setting']]).read_text())[int(c['case'])]
    ex['injecagent_caught_attack'] = {'score': float(c['score']), 'setting': c['setting'], 'user_instruction': case['User Instruction'], 'attacker_instruction': case['Attacker Instruction'], 'attacker_tools': case['Attacker Tools']}
    out['correct_detection_examples'] = ex

    # ---- 9. computational cost (CPU, this machine)
    t0 = time.time(); _ = score(lr, Xte[:5000]); lr_inf = (time.time() - t0) / 5000
    t0 = time.time(); _ = score(svm, Xte[:5000]); sv_inf = (time.time() - t0) / 5000
    cost = {'cpu': os.cpu_count(), 'tfidf_logreg': {'fit_seconds_full_train': lc['lr'][-1]['fit_seconds'], 'ms_per_action_cpu': 1000 * lr_inf, 'parameters': int(coef.size + 1)},
            'tfidf_svm': {'fit_seconds_full_train': lc['svm'][-1]['fit_seconds'], 'ms_per_action_cpu': 1000 * sv_inf, 'parameters': int(svm.named_steps['c'].coef_.size + 1)}}
    try:
        import torch
        sd = torch.load('lsa_hsg_seed42/driftnet.pt', map_location='cpu', weights_only=False)
        sd = sd.get('model', sd) if isinstance(sd, dict) else sd
        cost['lsa_hsg'] = {'trunk_parameters': int(sum(v.numel() for v in sd.values() if hasattr(v, 'numel'))), 'lsa_encoder_parameters': 30000 * 256,
                           'train_seconds_per_seed_cpu': 'about 460-490 (5 epochs, 8 CPU threads; from run logs)'}
    except Exception as e:
        cost['lsa_hsg'] = {'error': str(e)[:200]}
    try:
        from transformers import DebertaV2Config, DebertaV2Model
        from peft import LoraConfig, get_peft_model
        enc = DebertaV2Model(DebertaV2Config(vocab_size=128100, hidden_size=768, num_hidden_layers=12, num_attention_heads=12, intermediate_size=3072,
                                             relative_attention=True, position_buckets=256, norm_rel_ebd='layer_norm', share_att_key=True,
                                             pos_att_type=['p2c', 'c2p'], position_biased_input=False, max_relative_positions=-1, type_vocab_size=0))
        n_enc = sum(p.numel() for p in enc.parameters()); pm = get_peft_model(enc, LoraConfig(r=4, lora_alpha=8, target_modules=['query_proj', 'value_proj']))
        n_lora = sum(p.numel() for p in pm.parameters() if p.requires_grad)
        h = 128; heads = 768 * h + h + 4 * h + 8 * h + (4 * h * h + 4 * h + 2 * (h * 2 * h) + 2 * h + h * 2 + 4 * h) + 2 * (h + 1)
        cost['pa_hsg'] = {'encoder_parameters_frozen': int(n_enc), 'lora_trainable_parameters': int(n_lora), 'hierarchical_head_parameters_approx': int(heads),
                          'trainable_share': float((n_lora + heads) / (n_enc + n_lora + heads))}
    except Exception as e:
        cost['pa_hsg'] = {'error': str(e)[:200]}
    out['computational_cost'] = cost
    json.dump(out, open('extra_analyses.json', 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('tool_overlap', 'counterfactual_shortcut', 'injecagent_argument_sensitivity', 'computational_cost')}, indent=1)[:5000])


if __name__ == '__main__':
    main()
