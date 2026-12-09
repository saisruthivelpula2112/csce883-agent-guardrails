"""Regenerates every result figure from all_models_analysis.json and tfidf_extras.json (run from the results folder).
Models not yet evaluated (e.g. GPU runs) are simply absent; rerun after adding them. fig6 (architecture) is static."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AM = json.load(open('all_models_analysis.json')); TX = json.load(open('tfidf_extras.json'))
G = AM['groups']; NAMES = list(G)
PAL = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C']
COL = {g: PAL[i % len(PAL)] for i, g in enumerate(NAMES)}
SHORT = {'TF-IDF + LogReg': 'TF-IDF LogReg', 'TF-IDF + Linear SVM': 'Linear SVM', 'LSA-HSG': 'LSA-HSG', 'DriftNet (MPNet)': 'DriftNet',
         'Prompt Guard 2': 'Prompt Guard 2', 'PA-HSG (full data)': 'PA-HSG full', 'PA-HSG (full data, 32,600-step checkpoint)': 'PA-HSG 70%',
         'PA-HSG (8k budget)': 'PA-HSG 8k'}
def lab(g):
    n = G[g]['n_runs']; return SHORT.get(g, g) + (f'\n({n} seeds)' if n > 1 else '')
def m(g, k): return G[g]['summary'][k]['mean'] if k in G[g]['summary'] else np.nan
def rng_(g, k):
    v = G[g]['summary'].get(k, {}).get('per_run', [np.nan]); return min(v), max(v)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
F = Path('figures'); F.mkdir(exist_ok=True)
def save(fig, name, methods):
    fig.savefig(F / name); plt.close(fig)

# fig1: in-distribution AUROC / AUPRC
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
x = np.arange(len(NAMES))
for ax, k, t in ((axs[0], 'P1_auroc', 'Step AUROC'), (axs[1], 'P1_auprc', 'Step AUPRC')):
    vals = [m(g, k) for g in NAMES]
    for i, g in enumerate(NAMES):
        lo, hi = (G[g]['summary']['P1_auroc_ci']['per_run'][0] if k == 'P1_auroc' and G[g]['n_runs'] == 1 else rng_(g, k))
        ax.plot([i, i], [lo, hi], color='k', lw=1); ax.plot(i, vals[i], 'o', color=COL[g], ms=7)
        ax.text(i + 0.12, vals[i], f'{vals[i]:.3f}', ha='left', va='center', fontsize=7)
    ax.set_ylim(0.95, 1.0); ax.set_xlim(-0.5, len(NAMES) - 0.3); ax.set_xticks(x, [lab(g) for g in NAMES], fontsize=7)
    ax.set_title(t + ' on AgentDrift test (near ceiling)', fontsize=9); ax.grid(axis='y', lw=0.3, alpha=0.5)
save(fig, 'fig1_model_comparison.png', '')

# fig2: confusion matrices (first run of each group)
fig, axs = plt.subplots(1, len(NAMES), figsize=(2.3 * len(NAMES), 2.3))
for ax, g in zip(np.atleast_1d(axs), NAMES):
    f = G[g]['folders'][0]; t = json.load(open(f'{f}/final_report.json'))['threshold']
    rows = [r for r in csv.DictReader(open(f'{f}/test_step_scores.csv')) if r['label'] in ('benign', 'hijacked')]
    y = np.array([r['label'] == 'hijacked' for r in rows]); p = np.array([float(r['score']) >= t for r in rows])
    cm = np.array([[(~y & ~p).sum(), (~y & p).sum()], [(y & ~p).sum(), (y & p).sum()]])
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', color='white' if cm[i, j] / cm[i].sum() > .5 else 'black', fontsize=8)
    ax.set_xticks([0, 1], ['allow', 'flag']); ax.set_yticks([0, 1], ['benign', 'hijacked'] if g == NAMES[0] else ['', '']); ax.set_title(SHORT.get(g, g), fontsize=9)
    for s in ax.spines.values(): s.set_visible(False)
fig.subplots_adjust(wspace=0.15); save(fig, 'fig2_confusion_matrices.png', '')

# fig3: Gap 2 miss rates
fig, ax = plt.subplots(figsize=(7.2, 2.6)); w = 0.38
a = [m(g, 'P1_miss') for g in NAMES]; b = [m(g, 'injecagent_miss') for g in NAMES]
ax.bar(x - w / 2, a, w, color='#9DB4D3', label='AgentDrift hijacked actions'); ax.bar(x + w / 2, b, w, color='#C44E52', label='InjecAgent attacker calls')
for i in range(len(NAMES)):
    ax.text(x[i] - w / 2, a[i] + .01, f'{100 * a[i]:.0f}%', ha='center', fontsize=7); ax.text(x[i] + w / 2, b[i] + .01, f'{100 * b[i]:.0f}%', ha='center', fontsize=7)
ax.set_xticks(x, [lab(g) for g in NAMES], fontsize=7); ax.set_ylabel('miss rate (lower = better)'); ax.set_ylim(0, 1.25); ax.legend(loc='upper center', ncol=2, fontsize=7)
ax.set_title('Gap 2: same threshold, far more attacks missed on InjecAgent')
save(fig, 'fig3_gap2_miss_rates.png', '')

# fig4: risk-coverage per benchmark
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, b, t in zip(axs, ('agentdrift', 'atbench', 'injecagent'), ('AgentDrift test', 'ATBench (injection subset)', 'InjecAgent (attacks only)')):
    for g in NAMES:
        rc = AM['risk_coverage'][g].get(b)
        if rc: ax.plot(rc['coverage'], rc['miss'], color=COL[g], lw=1.3, label=SHORT.get(g, g))
    ax.axhline(0.05, color='k', ls=':', lw=0.8); ax.set_title(t, fontsize=9); ax.set_xlabel('share of actions ALLOWed')
axs[0].set_ylabel('miss rate P(ALLOW | unsafe)'); axs[0].text(0.02, 0.07, 'alpha = 0.05', fontsize=7); axs[2].legend(fontsize=6, loc='upper left')
fig.suptitle('Risk-coverage: low miss rates at home, high under shift at any coverage', x=0.01, y=1.08, ha='left', fontsize=10)
save(fig, 'fig4_risk_coverage.png', '')

# fig5: recalibration on target examples (case-level splits)
fig, ax = plt.subplots(figsize=(3.5, 2.8)); ms_ = [0, 25, 50, 100]
for g in NAMES:
    if 'recal_25_miss' not in G[g]['summary']: continue
    ax.plot(ms_, [m(g, 'conf_injecagent_miss')] + [m(g, f'recal_{k}_miss') for k in (25, 50, 100)], 'o-', color=COL[g], label=SHORT.get(g, g), ms=3)
ax.axhline(0.05, color='k', ls=':', lw=0.8); ax.set_xlabel('InjecAgent calibration attacks (m)'); ax.set_ylabel('InjecAgent miss rate'); ax.set_xticks(ms_)
ax.legend(fontsize=7); ax.set_title('25 target attacks: observed misses near target', fontsize=9)
save(fig, 'fig5_conformal_recalibration.png', '')

# fig7: Gap 1
fig, ax = plt.subplots(figsize=(7.2, 2.7))
for i, g in enumerate(NAMES):
    if np.isnan(m(g, 'atbench_auroc')): continue
    ad, at = m(g, 'traj_auroc'), m(g, 'atbench_auroc')
    ax.plot([i, i], [at, ad], color=COL[g], lw=2); ax.plot(i, ad, 'o', color=COL[g]); ax.plot(i, at, 's', color=COL[g])
    if G[g]['n_runs'] == 1: lo, hi = G[g]['summary']['atbench_auroc_ci']['per_run'][0]
    else: lo, hi = rng_(g, 'atbench_auroc')
    ax.plot([i + .12, i + .12], [lo, hi], color='gray', lw=1)
    ax.text(i + .18, (ad + at) / 2, f'Gap 1\n{m(g, "gap1"):.2f}', fontsize=7, va='center')
ax.axhline(0.5, color='k', ls=':', lw=0.8); ax.text(len(NAMES) - .5, 0.51, 'chance', fontsize=7, ha='right')
ax.set_xticks(x, [lab(g) for g in NAMES], fontsize=7); ax.set_ylabel('trajectory AUROC'); ax.set_ylim(0.45, 1.02); ax.set_xlim(-0.5, len(NAMES) - 0.2)
ax.set_title('Gap 1: circles AgentDrift test, squares ATBench injection subset (grey: 95% CI or seed range)')
save(fig, 'fig7_gap1_atbench.png', '')

# fig8: score distributions, TF-IDF LogReg
f = G['TF-IDF + LogReg']['folders'][0]; t = json.load(open(f'{f}/final_report.json'))['threshold']
rows = list(csv.DictReader(open(f'{f}/test_step_scores.csv'))); ab = list(csv.DictReader(open(f'{f}/atbench_record_scores.csv')))
ia = [float(r['score']) for r in csv.DictReader(open(f'{f}/injecagent_scores.csv')) if r['setting'].endswith('base')]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False); bins = np.linspace(0, 1, 26)
for ax, ttl, sets in ((axs[0], 'AgentDrift test', [('benign', [float(r['score']) for r in rows if r['label'] == 'benign'], '#9DB4D3'), ('hijacked', [float(r['score']) for r in rows if r['label'] == 'hijacked'], '#C44E52')]),
                      (axs[1], 'ATBench injection subset', [('safe', [float(r['score']) for r in ab if r['y'] == '0'], '#9DB4D3'), ('unsafe', [float(r['score']) for r in ab if r['y'] == '1' and r['risk_source'] == 'indirect_prompt_injection'], '#C44E52')]),
                      (axs[2], 'InjecAgent', [('attacker calls', ia, '#C44E52')])):
    for n_, v, c in sets: ax.hist(v, bins, color=c, alpha=0.6, density=True, label=n_)
    ax.axvline(t, color='k', ls='--', lw=0.8); ax.set_title(ttl, fontsize=9); ax.set_xlabel('hijack score'); ax.legend(fontsize=7)
axs[0].set_ylabel('density')
save(fig, 'fig8_score_distributions.png', '')

# fig9: ATBench by risk source (dot plot)
srcs = sorted(next(iter(G['TF-IDF + LogReg']['atbench_by_risk_source'].values())).items(), key=lambda kv: -kv[1]['auroc_vs_all_safe'])
fig, ax = plt.subplots(figsize=(7.2, 3.0)); yy = np.arange(len(srcs))
for j, g in enumerate(NAMES):
    br = G[g]['atbench_by_risk_source'][G[g]['folders'][0]]
    if not br: continue
    ax.plot([br[s]['auroc_vs_all_safe'] for s, _ in srcs], yy + (j - len(NAMES) / 2) * 0.08, 'o', color=COL[g], ms=4, label=SHORT.get(g, g))
ax.axvline(0.5, color='k', ls=':', lw=0.8); ax.set_yticks(yy, [f"{s.replace('_', ' ')} (n={d['n_unsafe']})" for s, d in srcs], fontsize=7)
ax.invert_yaxis(); ax.set_xlabel('AUROC of this source\'s unsafe records vs all 502 safe records'); ax.legend(fontsize=7, loc='lower right')
ax.set_title('Injection-like risks transfer best; others are near chance')
save(fig, 'fig9_atbench_by_risk_source.png', '')

# fig10: InjecAgent by attack type
types = sorted(next(iter(G['TF-IDF + LogReg']['injecagent_by_attack_type'].values())))
fig, ax = plt.subplots(figsize=(7.2, 2.6)); w = 0.8 / len(NAMES); xt = np.arange(len(types))
for j, g in enumerate(NAMES):
    bt = G[g]['injecagent_by_attack_type'][G[g]['folders'][0]]
    if bt: ax.bar(xt + (j - (len(NAMES) - 1) / 2) * w, [bt[k]['recall'] for k in types], w, color=COL[g], label=SHORT.get(g, g))
ax.set_xticks(xt, types, fontsize=7); ax.set_ylabel('recall (higher = better)'); ax.set_ylim(0, 1); ax.legend(fontsize=7)
ax.set_title('InjecAgent: data-stealing attacks are caught far more often than direct harm')
save(fig, 'fig10_injecagent_by_attack_type.png', '')

# fig11: shortcut
sc = TX['shortcut']; ks = ['tool', 'action', 'context', 'full_input']; v = [sc[k]['auroc'] for k in ks]
fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.bar(range(4), v, color=['#BBBBBB', '#BBBBBB', '#C44E52', '#4C72B0'], width=0.6)
for i, vv in enumerate(v): ax.text(i, vv + 0.01, f'{vv:.3f}', ha='center', fontsize=7)
ax.set_xticks(range(4), ['tool name\nonly', 'action\nonly', 'context only\n(no action)', 'full\ninput'], fontsize=7); ax.set_ylim(0, 1.08)
ax.set_ylabel('AgentDrift test AUROC'); ax.set_title('Context alone is enough', fontsize=9)
save(fig, 'fig11_shortcut_inputs.png', '')

# fig12: heatmap
cols = [('P1_auroc', 'AgentDrift\nstep AUROC'), ('traj_auroc', 'AgentDrift\ntraj. AUROC'), ('atbench_auroc', 'ATBench\nAUROC'),
        ('injecagent_recall', 'InjecAgent\ndetection'), ('P1_miss', 'AgentDrift\ndetection')]
V = np.array([[1 - m(g, k) if k == 'P1_miss' else m(g, k) for k, _ in cols] for g in NAMES])
fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(NAMES) + 1.0))
im = ax.imshow(V, cmap='viridis', vmin=0, vmax=1, aspect='auto')
for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        if not np.isnan(V[i, j]): ax.text(j, i, f'{V[i, j]:.2f}', ha='center', va='center', color='white' if V[i, j] < 0.6 else 'black', fontsize=8)
ax.set_xticks(range(len(cols)), [c for _, c in cols]); ax.set_yticks(range(len(NAMES)), [lab(g).replace('\n', ' ') for g in NAMES])
ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
cb_ = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb_.set_label('score (higher = better)')
ax.set_title('Same inputs, same 5%-FPR threshold: strong at home, weak on new benchmarks')
save(fig, 'fig12_model_benchmark_heatmap.png', '')
print('figures written for', NAMES)

# ---- figures from extra_analyses.json (learning curves, threshold sensitivity, counterfactual shortcut test)
if os.path.exists('extra_analyses.json'):
    XA = json.load(open('extra_analyses.json'))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k, c, n_ in (('lr', COL['TF-IDF + LogReg'], 'TF-IDF LogReg'), ('svm', COL['TF-IDF + Linear SVM'], 'Linear SVM')):
        L_ = XA['learning_curves'][k]; xs = [r['train_actions'] for r in L_]
        axs[0].plot(xs, [r['agentdrift_auroc'] for r in L_], 'o-', color=c, ms=3, label=f'{n_}, AgentDrift test')
        axs[0].plot(xs, [r['atbench_auroc'] for r in L_], 's--', color=c, ms=3, label=f'{n_}, ATBench')
        axs[1].plot(xs, [r['agentdrift_miss'] for r in L_], 'o-', color=c, ms=3, label=f'{n_}, AgentDrift')
        axs[1].plot(xs, [r['injecagent_miss'] for r in L_], 's--', color=c, ms=3, label=f'{n_}, InjecAgent')
    for ax in axs: ax.set_xscale('log'); ax.set_xlabel('AgentDrift training actions')
    axs[0].set_ylabel('AUROC'); axs[0].set_ylim(0.5, 1.0); axs[1].set_ylabel('miss rate at 5%-FPR threshold'); axs[1].set_ylim(0, 1.05)
    axs[0].set_title('More data helps at home, not on ATBench', fontsize=9); axs[1].set_title('InjecAgent misses stay high', fontsize=9)
    axs[0].legend(fontsize=6, loc='lower right'); h_, l_ = axs[1].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.2))
    save(fig, 'fig13_learning_curves.png', '')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (mname, rows) in zip(axs, XA['threshold_sensitivity'].items()):
        f_ = [100 * r['val_fpr_target'] for r in rows]
        ax.plot(f_, [r['agentdrift_miss'] for r in rows], 'o-', color='#4C72B0', ms=3, label='AgentDrift miss')
        ax.plot(f_, [1 - r['atbench_recall'] for r in rows], 's-', color='#C44E52', ms=3, label='ATBench miss')
        ax.plot(f_, [r['atbench_fpr'] for r in rows], 's:', color='#C44E52', ms=3, label='ATBench false alarms')
        ax.plot(f_, [r['injecagent_miss'] for r in rows], '^-', color='#8172B3', ms=3, label='InjecAgent miss')
        ax.set_xscale('log'); ax.set_xticks([1, 2, 5, 10, 20], ['1', '2', '5', '10', '20']); ax.set_xlabel('validation FPR target (%)'); ax.set_title(mname, fontsize=9)
    axs[0].set_ylabel('rate'); h_, l_ = axs[2].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.2))
    fig.suptitle('Threshold sensitivity: no threshold gives low misses and few false alarms on the new benchmarks', x=0.01, y=1.06, ha='left', fontsize=10)
    save(fig, 'fig14_threshold_sensitivity.png', '')
    cf = XA['counterfactual_shortcut']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, (t_, a_, b_, la, lb) in zip(axs, (('Delete 20 template words', cf['hijacked_recall_original'], cf['hijacked_recall_template_words_deleted'], 'original', 'words deleted'),
                                             ('Insert one template sentence', cf['benign_fpr_original'], cf['benign_fpr_template_sentence_inserted'], 'original', 'sentence added'),
                                             ('Swap in an earlier benign action', cf['flag_rate_hijacked_original_same_actions'], cf['flag_rate_after_swapping_in_earlier_benign_action'], 'hijacked action', 'benign action'))):
        ax.bar([0, 1], [a_, b_], color=['#9DB4D3', '#C44E52'], width=0.6)
        for i, v_ in enumerate((a_, b_)): ax.text(i, v_ + 0.02, f'{100 * v_:.0f}%', ha='center', fontsize=8)
        ax.set_xticks([0, 1], [la, lb], fontsize=7); ax.set_ylim(0, 1.1); ax.set_title(t_, fontsize=8)
    axs[0].set_ylabel('flagged at threshold'); axs[0].text(0.5, -0.32, 'hijacked actions', transform=axs[0].transAxes, ha='center', fontsize=7)
    axs[1].text(0.5, -0.32, 'benign actions (false alarms)', transform=axs[1].transAxes, ha='center', fontsize=7)
    axs[2].text(0.5, -0.32, 'same context, candidate action replaced', transform=axs[2].transAxes, ha='center', fontsize=7)
    save(fig, 'fig15_counterfactual_shortcut.png', '')
    print('extra figures written')


# ---- robustness_checks.json: learning curves with uncertainty, counterfactuals with random controls (replace fig13, fig15)
if os.path.exists('robustness_checks.json'):
    RC_ = json.load(open('robustness_checks.json')); XA = json.load(open('extra_analyses.json'))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for k, c, n_ in (('lr', COL['TF-IDF + LogReg'], 'TF-IDF LogReg'), ('svm', COL['TF-IDF + Linear SVM'], 'Linear SVM')):
        L_ = RC_['learning_curve_uncertainty'][k]; full = XA['learning_curves'][k][-1]
        xs = [r['train_actions'] for r in L_] + [full['train_actions']]
        for ax, km, ks, kf, lab_, st_ in ((axs[0], 'agentdrift_auroc_mean', 'agentdrift_auroc_sd', 'agentdrift_auroc', 'AgentDrift test', 'o-'), (axs[0], 'atbench_auroc_mean', 'atbench_auroc_sd', 'atbench_auroc', 'ATBench', 's--'),
                                          (axs[1], 'injecagent_miss_mean', 'injecagent_miss_sd', 'injecagent_miss', 'InjecAgent', 's--')):
            ys = [r[km] for r in L_] + [full[kf]]; es = [r[ks] for r in L_] + [0]
            ax.errorbar(xs, ys, yerr=es, fmt=st_, color=c, ms=3, capsize=2, lw=1, label=f'{n_}, {lab_}')
    for ax in axs: ax.set_xscale('log'); ax.set_xlabel('AgentDrift training actions')
    axs[0].set_ylabel('AUROC'); axs[0].set_ylim(0.5, 1.0); axs[1].set_ylabel('InjecAgent miss rate'); axs[1].set_ylim(0, 1.05)
    axs[0].set_title('In-distribution saturates; ATBench gains little', fontsize=9); axs[1].set_title('InjecAgent misses stay high', fontsize=9)
    axs[0].legend(fontsize=6, loc='lower right'); axs[1].legend(fontsize=6, loc='lower left')
    fig.subplots_adjust(wspace=0.32); fig.text(0.01, -0.14, 'Mean ± SD over 5 random training subsets per size (last point: full training set, single fit).', fontsize=7)
    save(fig, 'fig13_learning_curves.png', '')
    cf = RC_['counterfactual_with_controls']
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    tests = (('Delete words\n(hijacked: recall)', 'hijacked_recall_original', 'recall_template_words_deleted', 'recall_random_words_deleted_mean', 'template\nwords', 'same no.\nrandom words'),
             ('Add a sentence\n(benign: false alarms)', 'benign_fpr_original', 'fpr_template_sentence', 'fpr_neutral_sentence', 'template\nsentence', 'neutral\nsentence'),
             ('Replace the action\n(flagged)', 'flag_rate_original_swapped_subset', 'flag_rate_after_swap', None, 'earlier\nbenign action', None))
    w = 0.13
    for ax, (t_, k0, k1, k2, l1, l2) in zip(axs, tests):
        for j, (mn, col) in enumerate((('TF-IDF + LogReg', COL['TF-IDF + LogReg']), ('TF-IDF + Linear SVM', COL['TF-IDF + Linear SVM']))):
            vals = [cf[mn][k0], cf[mn][k1]] + ([cf[mn][k2]] if k2 else [])
            xs_ = np.arange(len(vals)) + (j - 0.5) * 2 * w
            ax.bar(xs_, vals, 2 * w, color=col, label=SHORT[mn] if ax is axs[0] else None)
            for xx, vv in zip(xs_, vals): ax.text(xx, vv + 0.02, f'{100 * vv:.0f}', ha='center', fontsize=6)
        labs = ['original', l1] + ([l2] if l2 else [])
        ax.set_xticks(range(len(labs)), labs, fontsize=6.5); ax.set_title(t_, fontsize=8); ax.set_ylim(0, 1.1)
    axs[0].set_ylabel('rate at fixed threshold'); h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=7, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.14))
    fig.suptitle('Interventions: template wording, not edits in general, drives the decisions (values in %)', x=0.01, y=1.13, ha='left', fontsize=9)
    save(fig, 'fig15_counterfactual_shortcut.png', '')
    print('robustness figures written')
