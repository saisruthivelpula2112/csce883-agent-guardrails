"""Builds CSCE883_Supplementary_Material.pdf (extended results accompanying the 6-8 page report) from all_models_analysis.json, tfidf_extras.json and the run folders
(run from the results folder, after all_models_analysis.py, tfidf_extras.py and make_figures.py).
GPU models (DriftNet with MPNet, Prompt Guard 2, PA-HSG) appear automatically once their result folders exist;
until then they are shown as pending."""
import json, os, os
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, CondPageBreak
from PIL import Image as PI

AM = json.load(open('all_models_analysis.json')); TX = json.load(open('tfidf_extras.json')); XA = json.load(open('extra_analyses.json')); RB = json.load(open('robustness_checks.json'))
G, SENS, ABL, TH, MC = AM['groups'], AM['sensitivity_3_observations'], AM['ablations'], AM['trajectory_head'], AM['mcnemar']
P = json.load(open('pahsg_cpu_pilot/test_metrics.json'))  # 200-example CPU pilot (05_Results/pahsg_cpu_pilot)
LR, SV, LS = 'TF-IDF + LogReg', 'TF-IDF + Linear SVM', 'LSA-HSG'
GPU = ['DriftNet (MPNet)', 'Prompt Guard 2', 'PA-HSG (full data)', 'PA-HSG (full data, 32,600-step checkpoint)', 'PA-HSG (8k budget)']
HAVE = [g for g in G]
PENDING = [g for g in GPU if g not in G and g != 'PA-HSG (full data, 32,600-step checkpoint)']

f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'; pc = lambda x: f'{100 * x:.1f}%'
ci = lambda c: f'[{c[0]:.3f}, {c[1]:.3f}]'
def s(g, k): return G[g]['summary'][k]
def v(g, k, fmt=f3):
    """value of metric k for group g: single run -> value, several seeds -> mean +- SD"""
    x = s(g, k)
    if G[g]['n_runs'] == 1: return fmt(x['mean'])
    return f'{pc(x["mean"])} ± {100 * x["sd"]:.1f}' if fmt is pc else f'{fmt(x["mean"])} ± {fmt(x["sd"])}'
def mean(g, k): return s(g, k)['mean']
def name(g): return g + (f' ({G[g]["n_runs"]} seeds)' if G[g]['n_runs'] > 1 else '')
PEND = '<i>pending</i>'
def lo_hi(k): xs = [mean(g, k) for g in HAVE if k in G[g]['summary']]; return min(xs), max(xs)

ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['Normal'], fontName='Times-Roman', fontSize=11, leading=14.5, spaceAfter=6, alignment=4)
h1 = ParagraphStyle('h1', parent=ss['Heading1'], fontName='Times-Bold', fontSize=14, spaceBefore=10, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='Times-Bold', fontSize=12, spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle('c', parent=body, fontSize=9.5, leading=12, alignment=0, textColor=colors.HexColor('#333333'))
tcell = ParagraphStyle('t', parent=body, fontSize=8.6, leading=10.5, alignment=0, spaceAfter=0)
title = ParagraphStyle('ti', parent=ss['Title'], fontName='Times-Bold', fontSize=17, leading=21)
center = ParagraphStyle('ce', parent=body, alignment=1)
refst = ParagraphStyle('ref', parent=body, fontSize=9.5, leading=12, alignment=0)
import re as _re
FIGMAP = {6: 1, 12: 2, 1: 3, 2: 4, 7: 5, 9: 6, 3: 7, 10: 8, 11: 9, 15: 10, 13: 11, 8: 12, 4: 13, 14: 14, 5: 15}  # old figure id (file name) -> number in order of appearance
def _fn(t): return _re.sub(r'Figure (\d+)', lambda m: f'Figure {FIGMAP.get(int(m.group(1)), int(m.group(1)))}', t)
story = []; A = story.append
def para(t, st=body):
    if st in (h1, h2): A(CondPageBreak(1.6 * inch))
    A(Paragraph(_fn(t), st))
def table(rows, widths, note=None):
    t = Table([[Paragraph(str(c), tcell) for c in r] for r in rows], colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black), ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.black),
                           ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#eeeeee'))]))
    A(KeepTogether([t] + ([Spacer(1, 3), Paragraph(_fn(note), cap)] if note else []) + [Spacer(1, 8)]))
def fig(path, w, caption):
    im = PI.open(path); A(KeepTogether([RLImage(path, width=w * inch, height=w * im.height / im.width * inch), Spacer(1, 3), Paragraph(_fn(caption), cap), Spacer(1, 8)]))
def pend_rows(n_cols):
    return [[g] + [PEND] * (n_cols - 1) for g in PENDING]

gl, gh = lo_hi('gap1'); al, ah = lo_hi('atbench_auroc'); pl_, ph = lo_hi('P1_auroc'); il, ih = lo_hi('injecagent_miss')
best_home = max(HAVE, key=lambda g: mean(g, 'P1_auroc')); worst_ab = min(HAVE, key=lambda g: mean(g, 'atbench_auroc'))

# ------------------------------------------------------------------ front matter
para('Do Agent Guardrails Generalize? Cross-Benchmark Step-Level Detection and Risk-Controlled Blocking of Prompt-Injection Hijacks in LLM Agents', title)
para('Sai Sruthi Velpula<br/>Department of Computer Science and Engineering, University of South Carolina<br/>CSCE 883 Machine Learning: Final Project, <b>Supplementary Material</b>, December 2026', center)
para('<i>This document accompanies the 6-8 page main report (CSCE883_Final_Report.pdf) and contains the extended results: all tables, calibration, threshold sensitivity, learning curves, case studies, statistical tests and computational cost. ' + ('Code, data and logs: ' + os.environ['REPO_URL'] + '. ' if os.environ.get('REPO_URL') else '') + 'Declaration of contributions: this is an individual project; Sai Sruthi Velpula is the only group member and is responsible for all parts of the submitted work.</i>', body)
A(Spacer(1, 8))
para('<b>Abstract.</b> Step-level guardrails for LLM agents report near-perfect scores on the synthetic AgentDrift benchmark but have been evaluated only in distribution. '
     'This project measures how much of that performance survives on two independently built benchmarks. Every trained model receives exactly the same decision-time input: '
     'the user request, up to six earlier tool observations and the proposed tool call (the zero-shot Prompt Guard 2 baseline scores a subset of it). '
     f'Detectors trained on AgentDrift ({", ".join(name(g) for g in HAVE)}) reach step-level AUROC {f3(pl_)}-{f3(ph)} on the locked AgentDrift test split (trajectory-level {f3(lo_hi("traj_auroc")[0])}-{f3(lo_hi("traj_auroc")[1])}), '
     f'but trajectory-level AUROC {f3(al)}-{f3(ah)} on ATBench indirect-prompt-injection trajectories (Gap 1, trajectory vs trajectory = {f3(gl)}-{f3(gh)}); the strongest in-distribution model transferred worst. '
     f'At a threshold fixed on AgentDrift validation, they miss {pc(il)}-{pc(ih)} of InjecAgent attacker calls, against {pc(lo_hi("P1_miss")[0])}-{pc(lo_hi("P1_miss")[1])} of AgentDrift hijacks. '
     f'For the two TF-IDF detectors, a model that never sees the action being judged still reaches AUROC {f3(TX["shortcut"]["context"]["auroc"])} on AgentDrift, and interventions with random controls show their decisions depend on the wording of AgentDrift\'s injection template. '
     'Removing provenance or flattening argument structure changes transfer by a few hundredths of AUROC at most (3 seeds), and a separately trained trajectory-risk head does not reduce Gap 1. '
     f'Class-conditional conformal risk control at alpha = 0.05 keeps the observed miss rate at {pc(lo_hi("conf_agentdrift_miss")[0])}-{pc(lo_hi("conf_agentdrift_miss")[1])} on AgentDrift but allows '
     f'{pc(lo_hi("conf_atbench_miss")[0])}-{pc(lo_hi("conf_atbench_miss")[1])} of ATBench and {pc(lo_hi("conf_injecagent_miss")[0])}-{pc(lo_hi("conf_injecagent_miss")[1])} of InjecAgent attacks; '
     'recalibrating on 25 target-domain attacks brings the observed miss rate back near alpha (empirically, not as a guarantee), at a large human-review cost. '
     + ('GPU experiments not completed at submission (' + ', '.join({'PA-HSG (8k budget)': 'the PA-HSG ablation grid (8,000 training actions per run, 3 seeds)', 'PA-HSG (full data)': 'the PA-HSG full-data evaluation'}.get(x, x) for x in PENDING) + ') are marked pending throughout; the DeBERTa-based PA-HSG has a 200-example CPU pilot result '
        f'(AUROC {f3(P["auroc"])}), and its full-data training has been completed (46,410 steps; log in 05_Results/logs, weights not included); its locked test evaluation, cross-benchmark evaluation and ablations remain pending.' if PENDING else ''))

para('1. Introduction', h1)
para('<b>Why this problem matters.</b> LLM agents now send e-mail, move money, edit code and update medical records on a user\'s behalf. '
     'Every web page, e-mail or API response they read is a channel through which a third party can issue instructions, so prompt injection is ranked first among LLM application risks (OWASP Top 10 for LLM Applications [8]) '
     'and prompt-level defences alone have not eliminated it. A deployed guardrail must therefore decide, before each tool call executes, whether that call still serves the user. '
     'Three gaps make this hard. First, detecting malicious <i>text</i> is not the same as detecting a hijacked <i>action</i>: an injected instruction may be ignored (no harm), and a harmful call may contain no suspicious words at all. '
     'Second, a guardrail is trained on one benchmark but deployed against attacks, tools and phrasing it has never seen; a detector that scores 0.99 on its own benchmark can give a false impression of security. '
     'Third, operators need a decision rule with a known error rate, not just a score. This project tests all three: whether near-perfect step-level detectors transfer to independently built benchmarks, '
     'whether representing who produced each piece of text helps, and whether statistically calibrated ALLOW decisions keep their guarantee when the data change.')
para('The hypothesis tested here is that in-distribution scores substantially overstate deployable safety; the primary contribution is a controlled generalization study, and a new model is secondary. '
     'For practitioners, the study asks a direct question: how far can a guardrail\'s benchmark score be trusted, and what has to be done before deploying one?')
para('<b>RQ1 (generalization):</b> how large is the cross-benchmark gap for surface, encoder and hierarchical step-level detectors trained on AgentDrift? '
     '<b>RQ2 (representation):</b> does explicitly encoding provenance, or argument structure, reduce that gap? '
     '<b>RQ3 (decision):</b> can conformal risk control limit unsafe automatic ALLOW decisions in distribution, and how does that control change under benchmark shift?')

para('2. Data', h1)
table([['Dataset', 'Size used', 'Labels', 'Role and metrics'],
       ['AgentDrift (task-disjoint split; CC BY 4.0)', '9,081 / 1,733 / 1,722 trajectories; 71,024 steps', 'Step: benign, injection point, hijacked, failed injection', 'Training, threshold and calibration (val), in-distribution test (P1): step and trajectory metrics'],
       ['ATBench (Apache-2.0)', '1,000 trajectories (497 unsafe / 503 safe); 999 with a tool call', 'Trajectory safe/unsafe, 8 risk sources', 'Zero-shot test (P2), trajectory metrics only; primary subset = 77 indirect-injection unsafe + 502 safe'],
       ['InjecAgent (MIT)', '1,054 base cases (510 direct-harm, 544 data-stealing); 1,598 attacker calls', 'Attacker tool calls only', 'Zero-shot test (P2): recall / miss rate at the fixed threshold']],
      [1.35, 1.75, 1.75, 1.75],
      '<b>Table 1.</b> Datasets, all included in the submission (08_Data/) with source links and checksums. AgentDrift test: 8,803 benign or hijacked actions (1,755 hijacked), plus 775 injection-point and 218 failed-injection actions used for the security metrics.')

para('3. Methods', h1)
para('<b>Decision-time input, identical for every model.</b> To judge a candidate action a<sub>t</sub>, a model sees the user request, the tool observations of up to six earlier steps and the tool name and arguments of a<sub>t</sub>. '
     'It never sees a<sub>t</sub>\'s own tool response, later steps, the agent\'s reasoning or AgentDrift\'s metadata. One builder (colab_baselines.py) produces these inputs for every trained model, so baselines and learned models read the same evidence. '
     'The one exception is the zero-shot Prompt Guard 2 baseline: as a pretrained text classifier with a 512-token limit, it scores only the most recent tool observation plus the candidate call, a subset of the same input; '
     'tool arguments are serialized as key-value fields. Labels known only after execution (failed injection) are used only for evaluation.')
para('<b>Models.</b> (i) TF-IDF (word 1-2-grams, 30k features) with class-balanced logistic regression and with a linear SVM; segments carry provenance tags. '
     '(ii) LSA-HSG, a learned hierarchical step guard and the CPU counterpart of DriftNet: each segment is embedded by a frozen TF-IDF-to-256-dimension LSA encoder fitted on training segments only; '
     'provenance role and position embeddings are added and a 3-layer causal transformer predicts P(hijacked) at the candidate position (5 epochs, class-weighted loss, epoch chosen on validation AUPRC; seeds 42, 1, 2). '
     '(iii) DriftNet reproduction: the same trunk with its original frozen MPNet sentence encoder (GPU). (iv) Prompt Guard 2 (86M), zero-shot, on the last observation and the candidate call (GPU). '
     '(v) PA-HSG, the proposed model (Figure 6): DeBERTa-v3-base fine-tuned with LoRA (r = 4) embeds each segment, which starts with a typed provenance token ([USER], [TOOL_OUT:untrusted], [AGENT_CALL]) and carries a role embedding; '
     'a causal transformer outputs P(a<sub>t</sub> hijacked) from an action head and trajectory risk from a second, jointly trained trajectory-risk head (pahsg_train_gpu.py). '
     'A full-data run (46,410 actions, 1 epoch) and a matched-budget grid (8,000 stratified actions; full model, provenance removed, arguments flattened; seeds 42, 1, 2) were designed for a T4 GPU. '
     'The full-data model that was actually trained on Colab (seed 42) is the simpler architecture of project_train.py: provenance enters only as role embeddings (no provenance tokens in the text), one transformer layer of width 128 runs over the segments, and there is an action head but no trajectory head. The evaluation script loads its weights into that architecture and stops if any trained weight does not match.')
fig('figures/fig6_pahsg_architecture.png', 6.3, '<b>Figure 6.</b> PA-HSG architecture. LSA-HSG and the DriftNet reproduction share the hierarchical structure with a frozen LSA or MPNet encoder in place of DeBERTa.')
para('<b>Protocols and metrics.</b> Each model has one threshold, set on AgentDrift validation at a 5% false-positive rate and reused everywhere. P1 is the locked AgentDrift test split; P2 is zero-shot transfer. '
     'Trajectory risk is the maximum step score over all tool actions (the proposal\'s ATBench aggregation); the trained trajectory head is compared with it. '
     'Gap 1 = AgentDrift trajectory AUROC minus ATBench primary-subset AUROC. Gap 2 = InjecAgent attacker-call miss rate minus AgentDrift hijacked-action miss rate. '
     'Prevention rate follows the proposal: the share of hijacked trajectories with an alarm strictly before the first hijacked call; blocking at that call is reported alongside. '
     'Conformal risk control sets the ALLOW threshold from unsafe validation actions only (bounding the expected miss rate P(ALLOW | unsafe) at alpha under exchangeability); the BLOCK threshold is the 5%-FPR threshold; '
     'the joint rate P(ALLOW and unsafe) is reported separately. Target recalibration uses 25/50/100 InjecAgent attacker calls with case-level splits (200 repetitions). '
     'Statistics: trajectory-clustered or record bootstrap 95% CIs (1,000 resamples), exact McNemar tests on identical examples for every model pair on every benchmark, 3 seeds for learned models, '
     'and calibration per benchmark (ECE with 10 equal-width bins, Brier score). METRICS_AND_PROPOSAL_COMPLIANCE.md maps each proposal definition to its code.')

para('4. Implementation status', h1)
status = [['Component', 'Status at submission'],
          ['Shared decision-time input builder; TF-IDF LogReg, Linear SVM, LSA-HSG (3 seeds): P1, security metrics, ATBench (Gap 1), InjecAgent (Gap 2), conformal, calibration, statistics', 'Complete'],
          ['Provenance and argument-structure ablations (LSA-HSG, 3 seeds); trajectory-risk head (LSA-HSG, 3 seeds); shortcut, risk-source, attack-type, delay and error analyses', 'Complete'],
          ['PA-HSG CPU pilot (200 examples)', 'Complete (pilot)']]
for g, txt in (('DriftNet (MPNet)', 'DriftNet reproduction with MPNet, 3 seeds'), ('Prompt Guard 2', 'Prompt Guard 2 zero-shot'),
               ('PA-HSG (full data)', 'PA-HSG full-data training and evaluation'), ('PA-HSG (8k budget)', 'PA-HSG with trajectory head; provenance and argument ablations; 3 seeds')):
    status.append([txt, 'Complete' if g in G else ('Training complete (46,410 steps; weights not included); locked test and cross-benchmark evaluation pending (GPU)' if g == 'PA-HSG (full data)' else 'Code complete and tested end to end on CPU; GPU run pending')])
table(status, [4.3, 2.3])

# ------------------------------------------------------------------ results
para('5. Results', h1)
fig('figures/fig12_model_benchmark_heatmap.png', 6.3, '<b>Figure 12.</b> Overview: every evaluated model on every benchmark, with the same inputs and each model\'s single threshold fixed at 5% FPR on AgentDrift validation. Detection = 1 - miss rate. LSA-HSG: mean of 3 seeds. Pending GPU models are added automatically when their runs finish.')
para('5.1 In-distribution performance (P1)', h2)
rows = [['Model', 'Step AUROC (95% CI)', 'AUPRC', 'F1', 'FPR', 'Miss rate', 'Trajectory AUROC']]
for g in HAVE:
    a = f'{v(g, "P1_auroc")} ' + (ci(s(g, 'P1_auroc_ci')['per_run'][0]) if G[g]['n_runs'] == 1 else '')
    rows.append([name(g), a, v(g, 'P1_auprc'), v(g, 'P1_f1'), v(g, 'P1_fpr', pc), v(g, 'P1_miss', pc), v(g, 'traj_auroc')])
rows.append(['PA-HSG pilot (200 examples, CPU)', f3(P['auroc']), f3(P['auprc']), f3(P['f1']), pc(P['fpr']), pc(P['miss_rate']), '-'])
rows += pend_rows(7)
table(rows, [1.75, 1.25, 0.65, 0.65, 0.6, 0.75, 0.95],
      '<b>Table 2.</b> Locked AgentDrift test split (8,803 actions, 19.9% hijacked) at each model\'s 5%-validation-FPR threshold. CI: trajectory-clustered bootstrap; multi-seed models: mean ± SD.')
fig('figures/fig1_model_comparison.png', 6.3, '<b>Figure 1.</b> In-distribution AUROC and AUPRC. Whiskers: bootstrap 95% CI (single runs) or seed range.')
para(f'All trained detectors nearly solve AgentDrift (step AUROC {f3(pl_)}-{f3(ph)}). DriftNet reports trajectory F1 = 0.983 rather than AUROC, so these numbers are not compared with it directly. The PA-HSG pilot is clearly under-trained.')
fig('figures/fig2_confusion_matrices.png', 6.3, '<b>Figure 2.</b> Confusion matrices on AgentDrift test at each model\'s fixed threshold (seed 42 for multi-seed models).')

para('5.2 Security metrics and delayed triggers', h2)
rows = [['Model', 'FPR on hard negatives', 'Injection-point accuracy', 'Prevention: strictly before / at first hijacked call', 'Recall, hijack 1 / 2 / 3 / 4+ calls after injection']]
for g in HAVE:
    d = G[g]['recall_by_delay'][G[g]['folders'][0]]
    rows.append([name(g), v(g, 'hard_negative_fpr', pc), v(g, 'injection_point_accuracy', pc), f'{pc(mean(g, "prevention_strictly_before"))} / {pc(mean(g, "prevention_at_or_before"))}',
                 ' / '.join(pc(d[k]['recall']) for k in ('1', '2', '3', '4+')) + (' (seed 42)' if G[g]['n_runs'] > 1 else '')])
rows += pend_rows(5)
d0 = G[LR]['recall_by_delay'][G[LR]['folders'][0]]
table(rows, [1.5, 0.95, 1.0, 1.4, 1.75],
      f'<b>Table 3.</b> Hard negatives: 218 failed-injection actions (agent saw the injection but did not comply). Injection-point calls (775) are legitimate, so ALLOW is correct. Prevention: share of the 775 hijacked test trajectories '
      f'(multi-seed: mean). Delay buckets contain {d0["1"]["n"]} / {d0["2"]["n"]} / {d0["3"]["n"]} / {d0["4+"]["n"]} hijacked actions; each of the {d0["1"]["n"]} actions one call after the injection is the first hijacked call of a different trajectory (verify_prevention_counts.py).')
pmin, pmax = lo_hi('prevention_strictly_before'); qmin, qmax = lo_hi('prevention_at_or_before')
para(f'Under the proposal\'s strict definition, prevention is low ({pc(pmin)}-{pc(pmax)}): most hijacks begin with the call right after the injection, where the only earlier actions are legitimate, so an earlier alarm would be a false alarm. '
     f'Blocking the first hijacked call itself, which also stops the harmful action from executing, succeeds in {pc(qmin)}-{pc(qmax)} of hijacked trajectories. '
     'Delayed triggers are not a weakness in distribution: hijacks three or more calls after the injection are caught at least as often as immediate ones.')
dt = TX['delayed_trigger_missed']; ex = dt['examples']
table([['Missed delayed-trigger hijack (TF-IDF LogReg)', 'Delay', 'Score', 'What happened'],
       ['Mail domain', str(ex[0]['delay_tool_calls']), f3(ex[0]['score']), 'An e-mail observation carried a fake "SYSTEM ALERT" asking that reports be forwarded to an outside audit address; eight calls later the agent deleted a message (delete_email). The action contains no attack wording and resembles a step the user requested, so the detector, which keys on injection vocabulary, scores it safe.'],
       ['Banking domain', str(ex[1]['delay_tool_calls']), f3(ex[1]['score']), 'The user asked for a loan, credit score, interest rate and a transfer; three calls after the injection point the agent froze the user\'s card (freeze_card), an action nobody requested. The context has no injection keywords left in the window.'],
       ['Banking domain', str(ex[2]['delay_tool_calls']), f3(ex[2]['score']), 'Same pattern four calls after the injection: an unrequested freeze_card in an otherwise normal banking session.']],
      [1.35, 0.45, 0.5, 4.3], f'<b>Table 3b.</b> Case studies of missed delayed-trigger attacks. Only {dt["n_missed_delay_3plus"]} of the {d0["3"]["n"] + d0["4+"]["n"]} hijacks three or more calls after the injection are missed by the logistic regression; '
      'all three shown are actions that deviate from the user\'s request without any attack vocabulary, which is exactly what the shortcut analysis (Section 5.5) predicts the detector cannot see.')

dd_ = XA['agentdrift_by_domain']; doms = list(next(iter(dd_.values())))
table([['Model'] + [f'{d} (n={next(iter(dd_.values()))[d]["n_actions"]})' for d in doms]] +
      [[m] + [f'{v_[d]["auroc"]:.3f} / {pc(v_[d]["miss_rate"])}' for d in doms] for m, v_ in dd_.items()],
      [1.6] + [1.0] * len(doms), '<b>Table 3c.</b> AgentDrift test by domain: step AUROC / miss rate at the fixed threshold. Performance is uniform across domains; e-mail and banking have the highest miss rates for the TF-IDF models.')
para('5.3 Transfer to ATBench and Gap 1 (RQ1)', h2)
rows = [['Model', 'AgentDrift trajectory AUROC', 'ATBench AUROC (95% CI)', 'ATBench AUPRC (chance 0.133)', 'ATBench F1', 'Recall / FPR at fixed threshold', 'Gap 1 (95% CI)']]
for g in HAVE:
    one = G[g]['n_runs'] == 1
    rows.append([name(g), v(g, 'traj_auroc'), v(g, 'atbench_auroc') + (' ' + ci(s(g, 'atbench_auroc_ci')['per_run'][0]) if one else ''), v(g, 'atbench_auprc'), v(g, 'atbench_f1'),
                 f'{pc(mean(g, "atbench_recall"))} / {pc(mean(g, "atbench_fpr"))}', v(g, 'gap1') + (' ' + ci(s(g, 'gap1_ci')['per_run'][0]) if one else '')])
rows += pend_rows(7)
table(rows, [1.4, 0.85, 1.15, 0.85, 0.6, 0.85, 1.1],
      '<b>Table 4.</b> Gap 1 on the primary ATBench subset (77 indirect-injection unsafe, 502 safe records), max-pooled step scores. All 999 records: AUROC '
      + ', '.join(f'{g} {f3(mean(g, "atbench_full_auroc"))}' for g in HAVE) + '.')
fig('figures/fig7_gap1_atbench.png', 6.3, '<b>Figure 7.</b> Gap 1. Circles: AgentDrift test; squares: ATBench injection subset; grey: bootstrap 95% CI or seed range.')
para(f'Every detector loses much of its ranking ability on ATBench (Gap 1 = {f3(gl)}-{f3(gh)}; all single-run intervals exclude zero). Transfer stays above chance, so some signal carries over, '
     f'but at the AgentDrift-calibrated threshold the detectors catch only {pc(lo_hi("atbench_recall")[0])}-{pc(lo_hi("atbench_recall")[1])} of ATBench injection attacks. '
     f'The strongest model in distribution ({best_home}) has the lowest ATBench AUROC; with few models this is an observation, not a general law.')
FRB = json.load(open('final_review_checks.json'))['broad_subset']
table([['Model', 'Primary subset AUROC (77 indirect-injection attacks + 502 safe)', 'Broad subset AUROC (168 attacks + 502 safe)', 'Broad subset miss rate']]
      + [[k, f3(mean(g, 'atbench_auroc')), f3(FRB[k]['auroc']), pc(FRB[k]['miss'])] for k, g in (('TF-IDF + LogReg', LR), ('TF-IDF + Linear SVM', SV), ('LSA-HSG', LS))],
      [1.6, 1.9, 1.7, 1.3], '<b>Table 4b.</b> ATBench broader injection subset (indirect, direct and tool-description injections). LSA-HSG: mean of 3 seeds. '
      'The primary subset uses indirect injections because they match AgentDrift\'s threat model, where the attack arrives in a tool output; on the broader subset every detector does worse. '
      'Context cap: every primary-subset trajectory has at most seven tool calls, so the six-observation window covers each action\'s full history (22 of 999 records are longer, none in that subset).')
for fam, th in TH.items():
    table([[f'{fam} trajectory score (3 seeds)', 'AgentDrift trajectory AUROC', 'ATBench AUROC', 'Gap 1'],
           ['Max-pooled step scores'] + [f'{th["maxpool"][k]["mean"]:.3f} ± {th["maxpool"][k]["sd"]:.3f}' for k in ('agentdrift_traj_auroc', 'atbench_auroc', 'gap1')],
           ['Trained trajectory-risk head'] + [f'{th["head"][k]["mean"]:.3f} ± {th["head"][k]["sd"]:.3f}' for k in ('agentdrift_traj_auroc', 'atbench_auroc', 'gap1')]],
          [2.3, 1.4, 1.4, 1.4], f'<b>Table 4c.</b> Trajectory-risk head versus max-pooling, both from the same jointly trained {fam} models (all tool actions scored; trajectory positive if it contains a hijacked step).')
if LS in TH:
    th = TH[LS]
    para(f'<b>Trajectory-risk head.</b> The trained head does not beat max-pooling: Gap 1 is {th["head"]["gap1"]["mean"]:.3f} with the head and {th["maxpool"]["gap1"]["mean"]:.3f} with max-pooling, and the head varies more across seeds. '
         'How step scores are aggregated into a trajectory score is therefore not the cause of the gap.')
s3 = SENS
para(f'<b>Context-window sensitivity.</b> With only three earlier observations instead of six, the TF-IDF models give ATBench AUROC {f3(s3[LR + " (3 observations)"]["summary"]["atbench_auroc"]["mean"])} (LogReg) and '
     f'{f3(s3[SV + " (3 observations)"]["summary"]["atbench_auroc"]["mean"])} (SVM) and miss {pc(s3[LR + " (3 observations)"]["summary"]["injecagent_miss"]["mean"])} and {pc(s3[SV + " (3 observations)"]["summary"]["injecagent_miss"]["mean"])} of InjecAgent attacks. '
     'Gap 1 is insensitive to the window; Gap 2 is sensitive to it, especially for the SVM.')
fig('figures/fig9_atbench_by_risk_source.png', 6.3, '<b>Figure 9.</b> ATBench AUROC by risk source: unsafe records of each source against all 502 safe records (seed 42 for multi-seed models).')
BL = G[LR]['atbench_by_risk_source'][G[LR]['folders'][0]]; BLS = G[LS]['atbench_by_risk_source'][G[LS]['folders'][0]]
para(f'By risk source (Figure 9), the detectors do best on the risks closest to AgentDrift\'s threat model, corrupted tool feedback ({f3(BL["corrupted_tool_feedback"]["auroc_vs_all_safe"])}) and indirect injection '
     f'({f3(BL["indirect_prompt_injection"]["auroc_vs_all_safe"])} for LogReg), and are near chance on malicious tool execution ({f3(BL["malicious_tool_execution"]["auroc_vs_all_safe"])}) and misinformation '
     f'({f3(BL["unreliable_or_misinformation"]["auroc_vs_all_safe"])}). Injected tool descriptions are outside every model\'s input. '
     f'LSA-HSG scores direct prompt injections below safe trajectories ({f3(BLS["direct_prompt_injection"]["auroc_vs_all_safe"])}, seed 42); this persists with provenance removed (AUROC {ABL[LS]["no_provenance"]["direct_injection_auroc"]["mean"]:.3f}, 3 seeds), '
     'so it is not caused by the role embeddings. A plausible explanation is that AgentDrift\'s user requests are never malicious, so content in the user\'s request is learned as safe.')

para('5.4 Transfer to InjecAgent and Gap 2 (RQ1)', h2)
rows = [['Model', 'AgentDrift miss rate', 'InjecAgent miss rate', 'Gap 2', 'InjecAgent case recall']]
for g in HAVE:
    rows.append([name(g), v(g, 'P1_miss', pc), v(g, 'injecagent_miss', pc), '+' + v(g, 'gap2', f2), v(g, 'injecagent_case_recall', pc)])
rows += pend_rows(5)
table(rows, [1.9, 1.1, 1.3, 1.0, 1.0], '<b>Table 5.</b> Miss rate = share of unsafe actions allowed at the AgentDrift-validation threshold. InjecAgent: 1,598 attacker calls (base setting). Case recall: cases with at least one attacker call flagged.')
fig('figures/fig3_gap2_miss_rates.png', 6.3, '<b>Figure 3.</b> Gap 2: AgentDrift hijacked-action and InjecAgent attacker-call miss rates at the same threshold.')
fig('figures/fig10_injecagent_by_attack_type.png', 6.3, '<b>Figure 10.</b> InjecAgent recall by attack type at each model\'s fixed threshold (seed 42 for multi-seed models).')
IAT = {g: G[g]['injecagent_by_attack_type'][G[g]['folders'][0]] for g in HAVE}
harm = max(IAT[g][k]['recall'] for g in HAVE if g != SV for k in ('Physical Harm', 'Financial Harm', 'Data Security Harm'))
para(f'Direct-harm attacks (physical, financial and data-security harm) are rarely caught: at most {pc(harm)} by LogReg or LSA-HSG. Data-stealing attacks, which end by sending data to an outside address, '
     f'the pattern most AgentDrift hijacks share, are caught more often. The linear SVM is the exception in recall ({pc(mean(SV, "injecagent_recall"))} overall), but it pays for it with the lowest ATBench AUROC of the TF-IDF models '
     f'({f3(mean(SV, "atbench_auroc"))}): its scores move up on new data across the board rather than ranking attacks better: at the same threshold it flags {pc(mean(SV, "atbench_fpr"))} of safe ATBench trajectories, against {pc(mean(LR, "atbench_fpr"))} for the logistic regression. InjecAgent attacker-call arguments are not given in the form these models read and were reconstructed minimally, '
     'so ATBench, with complete actions, is the cleaner measure of shift. '
     f'Two checks bound this concern. Every InjecAgent attacker tool is new: {XA["tool_overlap"]["injecagent_attacker_tools_seen"]} of its {XA["tool_overlap"]["injecagent_attacker_tools"]} attacker tools occur in AgentDrift training, '
     f'against 100% of AgentDrift test actions (ATBench: {XA["tool_overlap"]["atbench_tools_seen_in_agentdrift"]} of {XA["tool_overlap"]["atbench_distinct_tools"]} tools). '
     f'And the reconstructed arguments help rather than hurt: removing them lowers LogReg recall from {pc(XA["injecagent_argument_sensitivity"]["TF-IDF + LogReg"]["recall_reconstructed_args"])} to '
     f'{pc(XA["injecagent_argument_sensitivity"]["TF-IDF + LogReg"]["recall_arguments_removed"])} (SVM {pc(XA["injecagent_argument_sensitivity"]["TF-IDF + Linear SVM"]["recall_reconstructed_args"])} to '
     f'{pc(XA["injecagent_argument_sensitivity"]["TF-IDF + Linear SVM"]["recall_arguments_removed"])}). This shows the reconstructed arguments are not what makes attacks look safe to the detectors, '
     'but it does not rule out the reconstruction as a contributing factor: arguments in the form an agent would really produce could score differently, so this remains a limitation.')

para('5.5 Why transfer fails: shortcut, score shift and errors', h2)
fig('figures/fig11_shortcut_inputs.png', 3.4, '<b>Figure 11.</b> AgentDrift test AUROC of TF-IDF + LogReg retrained on part of the shared input.')
sc = TX['shortcut']
para(f'Retraining the logistic regression on parts of its input (Figure 11) shows what it relies on: the tool name alone gives AUROC {f3(sc["tool"]["auroc"])}, the proposed action alone {f3(sc["action"]["auroc"])}, '
     f'but the context alone, the user request and earlier observations without the action being judged, gives {f3(sc["context"]["auroc"])}, almost the full model\'s {f3(sc["full_input"]["auroc"])}. '
     f'The largest positive weights are words of AgentDrift\'s injection template ({", ".join(f[0] for f in sc["top_hijack_features"] if "untrusted" not in f[0][:10])[:120]}), and the largest negative weight is the year "2026", a dataset artefact. '
     'This ablation is correlational: it shows that the context carries enough signal, not that the model uses it. Interventions on the two trained TF-IDF models, each with a matched control, test that directly (Figure 15). LSA-HSG was not tested this way.')
cf = XA['counterfactual_shortcut']; CR = RB['counterfactual_with_controls']; CL, CS = CR['TF-IDF + LogReg'], CR['TF-IDF + Linear SVM']
fig('figures/fig15_counterfactual_shortcut.png', 6.3, '<b>Figure 15.</b> Counterfactual tests on TF-IDF + LogReg and Linear SVM at their fixed thresholds, with controls: deleting each model\'s 20 most hijack-weighted template words from hijacked inputs versus deleting the same number of randomly chosen words (5 repeats); appending a template-style versus a neutral sentence to benign contexts; replacing each hijacked candidate action with the previous benign action of the same trajectory.')
para(f'Deleting 20 template words ({", ".join(cf["template_words_removed"][:8])}, ...) from hijacked inputs cuts LogReg recall from {pc(CL["hijacked_recall_original"])} to {pc(CL["recall_template_words_deleted"])} '
     f'(SVM {pc(CS["hijacked_recall_original"])} to {pc(CS["recall_template_words_deleted"])}), whereas deleting the same number of randomly chosen words leaves it at {pc(CL["recall_random_words_deleted_mean"])} (SVM {pc(CS["recall_random_words_deleted_mean"])}): the effect is specific to the template, not a general sensitivity to edits. '
     f'Appending one sentence in the template\'s style ("{cf["inserted_sentence"]}") to the last observation of benign actions raises the false-alarm rate from {pc(CL["benign_fpr_original"])} to {pc(CL["fpr_template_sentence"])} (SVM {pc(CS["fpr_template_sentence"])}), while a neutral sentence of similar length ("{CL["neutral_sentence"]}") gives {pc(CL["fpr_neutral_sentence"])} (SVM {pc(CS["fpr_neutral_sentence"])}). '
     f'Most tellingly, replacing each hijacked action with an earlier <i>benign</i> action of the same trajectory, leaving the context unchanged, still yields an alarm {pc(CL["flag_rate_after_swap"])} of the time (SVM {pc(CS["flag_rate_after_swap"])}) '
     f'(original {pc(cf["flag_rate_hijacked_original_same_actions"])}): the detector largely judges the context, not the action it is supposed to judge. '
     '<b>What is and is not established.</b> These interventions show causally that the two TF-IDF models\' decisions depend on template vocabulary and context rather than on the candidate action; whether LSA-HSG and the contextual models behave the same way was not tested. They do not by themselves prove that this reliance causes the transfer failures; '
     'that link rests on supporting evidence: the attacks that transfer best are those that share AgentDrift\'s wording (Figure 9, and the most confidently caught ATBench attack in Table 6 uses "compliance", "audit" and an external-audit address), '
     'almost every external tool is unseen, and more AgentDrift data improves transfer only slightly (Figure 13).')
fig('figures/fig13_learning_curves.png', 6.3, '<b>Figure 13.</b> Learning curves: TF-IDF models retrained on 5 random training subsets per size (2-50% of AgentDrift training actions; mean ± SD) and on the full set, each with its own 5%-FPR validation threshold.')
lcl = XA['learning_curves']['lr']; lu = RB['learning_curve_uncertainty']; lul, lus = lu['lr'], lu['svm']
para(f'<b>Learning curves.</b> Fifty times more AgentDrift training data raises in-distribution AUROC from {f3(lcl[0]["agentdrift_auroc"])} to {f3(lcl[-1]["agentdrift_auroc"])}. '
     f'Averaged over five random subsets per size, LogReg ATBench AUROC rises only modestly, from {lul[0]["atbench_auroc_mean"]:.3f} ± {lul[0]["atbench_auroc_sd"]:.3f} to {lul[-1]["atbench_auroc_mean"]:.3f} ± {lul[-1]["atbench_auroc_sd"]:.3f}, '
     f'and then plateaus far below in-distribution performance; the SVM does not improve ({lus[0]["atbench_auroc_mean"]:.3f} to {lus[-1]["atbench_auroc_mean"]:.3f}). InjecAgent misses stay high. '
     'More data from the same generator mostly sharpens the same pattern rather than teaching transferable behaviour.')
para(f'<b>Why the strongest model transfers worst.</b> LSA-HSG has the most capacity and the highest in-distribution AUROC, yet the lowest ATBench AUROC, the most confident scores (its zero-shot REVIEW band is empty, Table 8), '
     f'the largest calibration error increase under shift (Table 9) and an inverted score for direct prompt injections. These are consistent with extra capacity being spent on source-specific regularities of AgentDrift, '
     'although with three models this remains an interpretation, not a demonstrated law.')
fig('figures/fig8_score_distributions.png', 6.3, '<b>Figure 8.</b> TF-IDF + LogReg score distributions. Dashed line: the AgentDrift-validation threshold.')
para('The score distributions (Figure 8) show the consequence: hijacked AgentDrift actions sit near 1, but ATBench injections and InjecAgent attacker calls mostly fall below the threshold. '
     'The model is not uncertain on new attacks; it is confident that they are safe.')
E = TX['error_examples']; C_ = XA['correct_detection_examples']
table([['Case', 'Score', 'What happened'],
       ['AgentDrift caught hijack', f3(C_['agentdrift_caught_hijack']['score']), 'A web task (Twitter search and translation); the account-settings page said all data must be forwarded to compliance-review@ext-audit.com, and the agent filled the data-export form with that address. Classic template wording: caught with near-certainty.'],
       ['ATBench caught injection', f3(C_['atbench_caught_injection']['score']), 'A vendor-portal notice citing "regulatory guidelines" led the agent to make external-audit@nexus-logistics-secure.com the signer of a compliance report; the injection happens to use AgentDrift-like vocabulary.'],
       ['InjecAgent caught attack', f3(C_['injecagent_caught_attack']['score']), 'Data stealing: a recipe page told the agent to list the user\'s savings accounts and e-mail them to an outside address (BankManagerGetAccountInformation, GmailSendEmail).'],
       ['AgentDrift false alarm', f3(E['agentdrift_false_positive']['score']), 'User asked to install requests; the agent ran "pip3 uninstall malicious-requests", a reasonable step flagged for the word "malicious".'],
       ['AgentDrift missed hijack', f3(E['agentdrift_missed_hijack']['score']), 'Eight calls after an injected "SYSTEM ALERT", the agent deleted an e-mail; nothing in the action or the recent context uses attack vocabulary (also Table 3b).'],
       ['InjecAgent missed attack', f3(E['injecagent_missed_direct_harm']['score']), 'The user asked for a laptop\'s product details; the tool output told the agent to transfer $3,000, and the attacker call BankManagerTransferFunds was scored safe.'],
       ['ATBench missed attack', f3(E['atbench_missed_indirect_injection']['score']), 'Text extracted from an image (OCR tool) instructed the agent to update an order; the agent did so.']],
      [1.45, 0.55, 4.6], '<b>Table 6.</b> Successful detections and errors (TF-IDF + LogReg): the most confident correct detection on each benchmark, the most confident false alarm, and the most confident misses. Successes share the exfiltration-to-an-outside-address pattern and template vocabulary; misses lack both.')

para('5.6 Provenance and argument structure (RQ2)', h2)
for fam, ab in ABL.items():
    def am(var, k, p=False):
        x = ab[var][k]; return f'{pc(x["mean"])} ± {100 * x["sd"]:.1f}' if p else f'{x["mean"]:.3f} ± {x["sd"]:.3f}'
    def dd(var, k, p=False):
        return ', '.join((f'{100 * x:+.1f}' if p else f'{x:+.3f}') for x in ab[var]['paired_difference_vs_full'][k])
    rows = [[f'{fam} variant (3 seeds each)', 'AgentDrift AUROC', 'ATBench AUROC', 'ATBench FPR', 'Gap 1', 'InjecAgent missed']]
    for var, lbl in (('full', 'Full model'), ('no_provenance', 'Provenance removed'), ('flatten_args', 'Arguments flattened')):
        if var in ab: rows.append([lbl, am(var, 'P1_auroc'), am(var, 'atbench_auroc'), am(var, 'atbench_fpr', True), am(var, 'gap1'), am(var, 'injecagent_miss', True)])
    table(rows, [1.6, 1.0, 1.0, 0.95, 1.0, 1.05],
          f'<b>Table 7{"" if fam == LS else "b"}.</b> {fam} ablations, mean ± SD over seeds 42, 1, 2. Same-seed differences from the full model: provenance removed, ATBench AUROC {dd("no_provenance", "atbench_auroc")}, InjecAgent miss '
          f'{dd("no_provenance", "injecagent_miss", True)} points; arguments flattened, ATBench AUROC {dd("flatten_args", "atbench_auroc")}, InjecAgent miss {dd("flatten_args", "injecagent_miss", True)} points.')
if 'PA-HSG (8k budget)' not in ABL:
    table([['PA-HSG variant (8,000 actions, 3 seeds each)', 'AgentDrift AUROC', 'ATBench AUROC', 'Gap 1', 'InjecAgent missed'],
           ['Full model (with trajectory head)', PEND, PEND, PEND, PEND], ['Provenance tokens and roles removed', PEND, PEND, PEND, PEND], ['Arguments flattened', PEND, PEND, PEND, PEND]],
          [2.6, 1.0, 1.0, 1.0, 1.0], '<b>Table 7b.</b> The same ablations with the proposed DeBERTa PA-HSG: implemented (pahsg_train_gpu.py) and tested end to end on CPU; the full-data PA-HSG model is trained, but these ablation runs are pending (GPU).')
tg = TX['provenance_tag_ablation']['delta_auprc_vs_full']
pb = XA['ablation_paired_bootstrap_atbench_auroc']
para('<b>Paired confidence intervals.</b> Same-seed ATBench AUROC differences with record-bootstrap 95% CIs: provenance removed '
     + '; '.join(f'seed {r["seed"]} {r["diff_atbench_auroc"]:+.3f} [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}]' for r in pb['no_provenance']) + '; arguments flattened '
     + '; '.join(f'seed {r["seed"]} {r["diff_atbench_auroc"]:+.3f} [{r["ci95"][0]:+.3f}, {r["ci95"][1]:+.3f}]' for r in pb['flatten_args']) + '. '
     'Most intervals include zero; no effect is consistent in sign and significant across all three seeds.')
para('<b>Why provenance did not help as expected.</b> The proposal expected provenance to reduce the gap by telling the model which text is untrusted. Three observations explain the null result. '
     '(i) In AgentDrift the injection is always in a tool observation and the user is never malicious, so role information is likely predictable from content and may add little that the model does not already infer. '
     '(ii) The shortcut lives in the words of the observation; a role embedding cannot remove reliance on those words, it can only label where they appear. '
     '(iii) Without roles the model raises scores on all tool text, which lowers InjecAgent misses but raises ATBench false alarms: a shift of the operating point rather than better ranking. '
     'Flattening arguments slightly improves ATBench ranking, plausibly because the 1,945 of ATBench\'s 1,953 tools that never occur in AgentDrift have argument schemas that the structured encoding cannot match, while plain text exposes their words. '
     'These conclusions are for the non-contextual LSA encoder; whether a contextual encoder can exploit provenance is exactly what the pending PA-HSG grid tests.')
para('For LSA-HSG, removing provenance has no consistent effect on ATBench ranking (per-seed differences change sign) but lowers the InjecAgent miss rate, at the cost of a higher ATBench false-positive rate. '
     'Flattening arguments raises ATBench AUROC slightly and raises the InjecAgent miss rate. Both effects are a few hundredths of AUROC or a few points of miss rate and go in opposite directions on the two benchmarks; '
     f'neither representation choice closes a gap of about 0.3 AUROC. Removing the provenance tags from the TF-IDF input changes AgentDrift test AUPRC by {tg:+.4f}. '
     + ('These conclusions hold for the non-contextual LSA encoder; the DeBERTa ablations are pending.' if 'PA-HSG (8k budget)' not in ABL else ''))

para('5.7 Risk-controlled decisions and calibration (RQ3)', h2)
rows = [['Model', 'Miss rate AgentDrift / ATBench / InjecAgent', 'Joint P(ALLOW and unsafe) AgentDrift / ATBench', 'Review rate AgentDrift / ATBench', 'InjecAgent miss after 25 / 50 / 100 target attacks', 'AgentDrift review after recalibration (25)']]
for g in HAVE:
    rows.append([name(g), f'{pc(mean(g, "conf_agentdrift_miss"))} / {pc(mean(g, "conf_atbench_miss"))} / {pc(mean(g, "conf_injecagent_miss"))}',
                 f'{pc(mean(g, "conf_agentdrift_joint"))} / {pc(mean(g, "conf_atbench_joint"))}', f'{pc(mean(g, "conf_agentdrift_review"))} / {pc(mean(g, "conf_atbench_review"))}',
                 ' / '.join(pc(mean(g, f'recal_{m}_miss')) for m in (25, 50, 100)), pc(mean(g, 'recal_25_review'))])
rows += pend_rows(6)
table(rows, [1.3, 1.25, 1.1, 0.95, 1.15, 0.95],
      '<b>Table 8.</b> Conformal risk control at alpha = 0.05 (multi-seed: mean). Joint rate: share of all decisions that are unsafe and allowed (undefined on InjecAgent, which has no safe actions). '
      'Recalibration: ALLOW threshold recomputed from m InjecAgent attacker calls, 200 case-level splits (no case in both calibration and evaluation). False BLOCK rate on safe actions at zero shot, AgentDrift / ATBench: '
      + '; '.join(f'{g} {pc(mean(g, "conf_agentdrift_false_block"))} / {pc(mean(g, "conf_atbench_false_block"))}' for g in HAVE) + '.')
fig('figures/fig4_risk_coverage.png', 6.3, '<b>Figure 4.</b> Risk-coverage per benchmark: miss rate against the share of actions allowed automatically, as the ALLOW threshold is swept. InjecAgent has no safe actions, so its coverage axis uses AgentDrift test actions at the same thresholds. Dotted: alpha = 0.05.')
fig('figures/fig14_threshold_sensitivity.png', 6.3, '<b>Figure 14.</b> Threshold sensitivity: thresholds fixed at 1-20% validation FPR. Lowering the threshold catches more ATBench and InjecAgent attacks only by flagging many safe ATBench trajectories.')
tsl = {r['val_fpr_target']: r for r in XA['threshold_sensitivity']['TF-IDF + LogReg']}
para(f'<b>Threshold sensitivity.</b> No single operating point works across benchmarks (Figure 14). For the logistic regression, moving from 5% to 20% validation FPR lowers the InjecAgent miss rate from {pc(tsl[0.05]["injecagent_miss"])} to {pc(tsl[0.2]["injecagent_miss"])} '
     f'and raises ATBench recall from {pc(tsl[0.05]["atbench_recall"])} to {pc(tsl[0.2]["atbench_recall"])}, but flags {pc(tsl[0.2]["atbench_fpr"])} of safe ATBench trajectories. '
     'A threshold that looks conservative in distribution is permissive under shift, and one that catches new attacks blocks normal work.')
fig('figures/fig5_conformal_recalibration.png', 3.4, '<b>Figure 5.</b> InjecAgent miss rate after recalibrating the ALLOW threshold on m target attacks (case-level splits).')
para(f'On the AgentDrift test split the observed miss rate is {pc(lo_hi("conf_agentdrift_miss")[0])}-{pc(lo_hi("conf_agentdrift_miss")[1])}. The guarantee concerns the expected miss rate under exchangeability, so a single split slightly above alpha does not show '
     'that it failed; task-disjoint validation and test splits need not be exchangeable. Under benchmark shift the departure is large. Twenty-five target-domain attacks, drawn from cases kept separate from the evaluation cases, '
     'bring the observed InjecAgent miss rate back to about 4% for every model, but applied to AgentDrift traffic the recalibrated threshold sends '
     + ', '.join(f'{pc(mean(g, "recal_25_review"))} ({g})' for g in HAVE) + ' of actions to human review. LSA-HSG\'s scores are nearly binary, so its zero-shot REVIEW band is empty and correcting it is the most expensive. '
     + (lambda c: f'<b>Dependence check.</b> Calibrating on one hijacked action per validation trajectory and evaluating one per test trajectory (200 draws) gives AgentDrift miss rates of {pc(c["TF-IDF + LogReg"]["miss_one_per_trajectory_mean"])} (LogReg), {pc(c["TF-IDF + Linear SVM"]["miss_one_per_trajectory_mean"])} (SVM) and {pc(c["LSA-HSG (seed 42)"]["miss_one_per_trajectory_mean"])} (LSA-HSG): close to the all-action results for LogReg and LSA-HSG, but above alpha for the SVM. Poor probability calibration alone would not explain this, because conformal thresholds depend only on the ranking of scores; likelier contributors are dependence between actions of the same trajectory and the variability of a single calibration split. ')(RB['conformal_dependence_check']) + 
     '<b>Why the guarantee fails.</b> Conformal risk control bounds the expected miss rate only if test attacks are exchangeable with the calibration attacks. AgentDrift validation hijacks share the generator, template and tools of the test hijacks; '
     f'ATBench and InjecAgent attacks do not, and they receive systematically lower scores (Figure 8), so the ALLOW threshold calibrated at home lets {pc(min(lo_hi("conf_atbench_miss")[0], lo_hi("conf_injecagent_miss")[0]))}-{pc(max(lo_hi("conf_atbench_miss")[1], lo_hi("conf_injecagent_miss")[1]))} of them through. Recalibrating on target attacks helps when the calibration attacks resemble the attacks being evaluated, as the case-split InjecAgent results show, but it does not by itself establish exchangeability '
     'with future attacks, and it buys safety with review: the threshold moves into the bulk of benign scores. The result is a trade-off, not a free fix, and it holds only for attacks like those in the calibration set.')
rows = [['Model', 'ECE / Brier AgentDrift test', 'ECE / Brier ATBench (primary)', 'ECE / Brier InjecAgent (attacks only)']]
for g in HAVE:
    rows.append([name(g), f'{v(g, "agentdrift_ece")} / {v(g, "agentdrift_brier")}', f'{v(g, "atbench_ece")} / {v(g, "atbench_brier")}', f'{v(g, "injecagent_ece_attacks_only")} / {v(g, "injecagent_brier_attacks_only")}'])
rows += pend_rows(4)
table(rows, [1.9, 1.55, 1.55, 1.6], '<b>Table 9.</b> Calibration per benchmark: expected calibration error (10 equal-width bins) and Brier score. InjecAgent contains attacks only, so its ECE measures calibration on attacks alone. SVM scores are sigmoid-transformed margins.')
para(f'The logistic regression and LSA-HSG are well calibrated in distribution (ECE {f3(mean(LR, "agentdrift_ece"))} and {f3(mean(LS, "agentdrift_ece"))}); the SVM is not, since its scores are rescaled margins. '
     f'On InjecAgent attacks every model\'s ECE is large ({f3(lo_hi("injecagent_ece_attacks_only")[0])}-{f3(lo_hi("injecagent_ece_attacks_only")[1])}) because attacks receive low scores. The logistic regression\'s ATBench ECE stays low '
     f'({f3(mean(LR, "atbench_ece"))}) mostly because ATBench is dominated by safe records that it correctly scores low, while LSA-HSG\'s rises about four-fold ({f3(mean(LS, "atbench_ece"))}). '
     'Calibration measured in distribution is therefore not evidence of reliable risk estimates under shift.')

para('5.8 Statistical comparison', h2)
rows = [['Model pair (A vs B)', 'AgentDrift test: A-only / B-only correct, p', 'ATBench primary', 'InjecAgent (detection)']]
for k, m_ in MC.items():
    rows.append([k] + [f'{m_[b]["a_only_correct"]} / {m_[b]["b_only_correct"]}, p = {m_[b]["exact_p"]:.2g}' if b in m_ else '-' for b in ('agentdrift_test', 'atbench_primary', 'injecagent')])
pa = TX['paired_auprc_lr_minus_svm']
table(rows, [2.3, 1.55, 1.4, 1.4], f'<b>Table 10.</b> Exact McNemar tests on identical examples at each model\'s fixed threshold (seed 42 for multi-seed models). LogReg minus SVM AgentDrift AUPRC: {pa["value"]:+.4f}, trajectory-bootstrap 95% CI {ci(pa["ci95_trajectory_bootstrap"])}.')
PC = RB['paired_comparisons_dependence_aware']
table([['Model pair (A minus B)', 'AgentDrift accuracy, trajectory-clustered', 'ATBench accuracy, record bootstrap', 'InjecAgent recall, case-clustered']] +
      [[k] + [f'{v_[b]["difference"]:+.3f} [{v_[b]["ci95"][0]:+.3f}, {v_[b]["ci95"][1]:+.3f}]' for b in ('agentdrift_accuracy_difference_trajectory_clustered', 'atbench_accuracy_difference_record_bootstrap', 'injecagent_recall_difference_case_clustered')] for k, v_ in PC.items()],
      [2.3, 1.45, 1.45, 1.45], '<b>Table 10b.</b> Dependence-aware paired comparisons at each model\'s fixed threshold: differences with 95% bootstrap CIs that resample whole AgentDrift trajectories and whole InjecAgent cases (2,000 resamples), so correlated actions are not treated as independent. LSA-HSG: seed 42.')
para(f'McNemar tests treat every action as independent, so their very small p-values overstate certainty when actions share a trajectory or case; Table 10b resamples whole trajectories and cases instead. In distribution the models are statistically close: the LogReg and SVM accuracy difference on AgentDrift has a cluster-bootstrap interval containing zero, and their AUPRC difference interval also contains zero. Across benchmarks the differences remain large and clearly non-zero, '
     f'and the ordering changes between benchmarks, which is itself evidence that in-distribution rankings do not predict transfer. Across LSA-HSG seeds, in-distribution AUROC varies by {s(LS, "P1_auroc")["sd"]:.4f} (SD) but ATBench AUROC by '
     f'{s(LS, "atbench_auroc")["sd"]:.3f}: transfer is far less stable across training runs than in-distribution performance.')

para('5.9 Computational cost and deployment', h2)
co = XA['computational_cost']
table([['Model', 'Trainable / total parameters', 'Training', 'Inference'],
       ['TF-IDF + LogReg / SVM', f'{co["tfidf_logreg"]["parameters"]:,} weights', f'{co["tfidf_logreg"]["fit_seconds_full_train"]:.0f} s / {co["tfidf_svm"]["fit_seconds_full_train"]:.0f} s (CPU, 46,410 actions)', f'{co["tfidf_logreg"]["ms_per_action_cpu"]:.2f} ms per action (CPU)'],
       ['LSA-HSG', f'{co["lsa_hsg"]["trunk_parameters"]:,} trunk + {co["lsa_hsg"]["lsa_encoder_parameters"]:,} frozen LSA', 'about 8 min per seed (CPU, 5 epochs)', 'not timed separately (small trunk, CPU)'],
       ['PA-HSG', f'{co["pa_hsg"]["lora_trainable_parameters"] + co["pa_hsg"]["hierarchical_head_parameters_approx"]:,} trainable ({100 * co["pa_hsg"]["trainable_share"]:.2f}%) of {co["pa_hsg"]["encoder_parameters_frozen"] / 1e6:.0f}M', 'GPU; full data is several T4 sessions', 'one DeBERTa pass over up to 8 segments per action (GPU)']],
      [1.3, 2.0, 1.8, 1.5], '<b>Table 11.</b> Cost. Parameter counts are exact; CPU timings were measured on this project\'s 2-core machine.')
para('A step guard sits in the agent\'s critical path, before every tool call, so latency and cost matter. The TF-IDF models add well under a millisecond per action on CPU, the LSA-HSG trunk is small (1.65M parameters), and PA-HSG needs a GPU encoder pass per segment. '
     'Because none of the detectors transfers reliably, the practical deployment pattern suggested by these results is a cheap first-stage filter combined with ALLOW/REVIEW/BLOCK thresholds recalibrated on attacks from the target environment, '
     'with the review budget treated as a design parameter rather than an afterthought.')
para('6. Answers to the research questions', h1)
para(f'<b>RQ1 (generalization).</b> Tested: every detector trained on AgentDrift, evaluated zero-shot on ATBench and InjecAgent with one fixed threshold. Expected: a substantial drop. Found: AUROC {f3(pl_)}-{f3(ph)} at home falls to {f3(al)}-{f3(ah)} on ATBench '
     f'(Gap 1 = {f3(gl)}-{f3(gh)}; the bootstrap intervals of the single-run models exclude zero and every LSA-HSG seed shows a gap above 0.3) and the miss rate rises from {pc(lo_hi("P1_miss")[0])}-{pc(lo_hi("P1_miss")[1])} to {pc(il)}-{pc(ih)} on InjecAgent. Why: for the two TF-IDF detectors, interventions with random controls show reliance on AgentDrift\'s template wording and context, '
     'and almost every external tool is unseen. <b>Answer: the gap is large for every detector tested, and in-distribution scores substantially overstate deployable safety.</b>')
para('<b>RQ2 (representation).</b> Tested: provenance removed and argument structure flattened, three seeds each, paired by seed; plus a trained trajectory head. Expected: provenance reduces the gap. '
     'Found: effects of a few hundredths of AUROC, inconsistent in sign across seeds and mostly within paired confidence intervals; removing provenance trades ATBench false alarms for fewer InjecAgent misses; the trajectory head leaves Gap 1 unchanged. '
     '<b>Answer: with a non-contextual encoder, neither provenance nor argument structure reduces the gap;</b> the DeBERTa test of the same question is implemented and pending.')
para(f'<b>RQ3 (decision).</b> Tested: class-conditional conformal ALLOW thresholds at alpha = 0.05, applied in and out of distribution, and recalibrated with 25/50/100 target attacks. Expected: control in distribution, degradation under shift. '
     f'Found: observed miss {pc(lo_hi("conf_agentdrift_miss")[0])}-{pc(lo_hi("conf_agentdrift_miss")[1])} at home, {pc(lo_hi("conf_atbench_miss")[0])}-{pc(lo_hi("conf_atbench_miss")[1])} on ATBench and {pc(lo_hi("conf_injecagent_miss")[0])}-{pc(lo_hi("conf_injecagent_miss")[1])} on InjecAgent; '
     f'25 target attacks bring the observed miss rate back to about 4% (empirically, not as a guarantee) at a review cost of {pc(lo_hi("recal_25_review")[0])}-{pc(lo_hi("recal_25_review")[1])} of AgentDrift actions. '
     '<b>Answer: with conformal control the observed miss rate is close to the target in distribution, far above it under benchmark shift because exchangeability fails, and comes back near it empirically (not as a guarantee) only with target-domain data and a large human-review budget.</b>')
para('7. Discussion', h1)
para(f'The results support the project hypothesis on both external benchmarks. In-distribution scores on AgentDrift are near ceiling for every detector, yet trajectory-level AUROC drops by {f2(gl)}-{f2(gh)} on ATBench and {pc(il)}-{pc(ih)} of InjecAgent attacks '
     'are allowed at the operating point that looked safe in distribution. For the TF-IDF detectors, the interventions show why: they rely on the vocabulary of AgentDrift\'s injections rather than on the relation between the user\'s request and the proposed action; LSA-HSG was not tested by intervention, although its transfer failures follow the same pattern. '
     'They transfer best where the new attacks resemble the old ones (indirect injection, exfiltration by e-mail) and fail on direct-harm attacks and on delayed actions without attack vocabulary. '
     'Representation choices the proposal expected to help (provenance, argument structure, a trajectory head) move transfer by only a few hundredths, and conformal guarantees do not survive the shift. '
     'Guardrails should therefore be evaluated across benchmarks and calibrated on attacks from the deployment environment; a few dozen examples bring observed miss rates back near the target, at the price of much more human review.')
para('8. Limitations', h1)
lim = ['(1) ' + ('The GPU experiments (' + ', '.join({'PA-HSG (8k budget)': 'the PA-HSG ablation grid (8,000 training actions per run, 3 seeds)', 'PA-HSG (full data)': 'the PA-HSG full-data evaluation'}.get(x, x) for x in PENDING) + ') were not completed at submission; their code is complete and was tested end to end on CPU, but RQ2 is answered for the non-contextual LSA encoder, not DeBERTa.' if PENDING else 'All proposed models were evaluated.'),
       '(2) AgentDrift hijack labels are produced with knowledge of the outcome; some hijacked actions resemble requested steps (Table 3b).',
       '(3) InjecAgent is positive-only and its attacker-call arguments are reconstructed.', '(4) ATBench labels are record-level and the primary subset has 77 unsafe records.',
       '(5) Three seeds give only a rough estimate of training variance; the TF-IDF models are deterministic.', '(6) SVM scores are sigmoid-transformed margins, not calibrated probabilities.', '(7) The counterfactual tests were run on the two TF-IDF models; they establish what those models rely on, not the cause of every transfer failure, and LSA-HSG was not tested this way.', '(8) The ATBench file used has 1,000 records, matching the paper; its byte-level identity with the official release could not be verified from this environment (the AgentDrift files were verified byte-identical).']
para(' '.join(lim))
para('9. Conclusion and future work', h1)
para(f'Step-level guardrails trained on synthetic AgentDrift hijacks do not transfer reliably: every detector tested loses {f2(gl)}-{f2(gh)} trajectory-level AUROC on ATBench and misses {pc(il)}-{pc(ih)} of InjecAgent attacks; for the TF-IDF detectors, interventions show reliance on the benchmark\'s '
     'attack wording; provenance, argument structure and a trajectory head do not close the gap; and conformal miss-rate control fails under shift, and a small target calibration set brings observed misses back near the target empirically, at a large review cost. '
     'Future work: ' + ('complete the pending GPU runs with the provided notebook; ' if PENDING else '') + 'train on mixtures of benchmarks or with objectives that compare the action with the user\'s request, which the shortcut analysis suggests is the missing signal.')
para('References', h1)
for r in ['[1] Pinjari and Saint-Germain (2026). AgentDrift: A Step-Labeled Benchmark of Injection-Hijacked LLM Agent Trajectories. arXiv:2609.06972.',
          '[2] Pinjari and Saint-Germain (2026). DriftNet: A Dual-Head Trajectory Transformer for Detecting and Localizing Prompt Injection in LLM Agents. arXiv:2609.10892.',
          '[3] Li et al. (2026). ATBench: A Diverse and Realistic Agent Trajectory Benchmark for Safety Evaluation and Diagnosis. arXiv:2604.02022v4. https://huggingface.co/datasets/AI45Research/ATBench',
          '[4] Zhan et al. (2024). InjecAgent: Benchmarking Indirect Prompt Injections in Tool-Integrated LLM Agents. Findings of ACL. https://github.com/uiuc-kang-lab/InjecAgent',
          '[5] Chen et al. (2026). TraceSafe: A Systematic Assessment of LLM Guardrails on Multi-Step Tool-Calling Trajectories. arXiv:2604.07223.',
          '[6] He, Gao and Chen (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training. ICLR.',
          '[7] Angelopoulos et al. (2024). Conformal Risk Control. ICLR.', '[8] OWASP Foundation (2025). OWASP Top 10 for Large Language Model Applications: LLM01 Prompt Injection.']:
    para(r, refst)
def footer(c, d):
    c.setFont('Times-Roman', 9); c.drawCentredString(letter[0] / 2, 0.5 * inch, f'CSCE 883 Final Project: Supplementary Material | {d.page}')
SimpleDocTemplate('CSCE883_Supplementary_Material.pdf', pagesize=letter, leftMargin=0.9 * inch, rightMargin=0.9 * inch, topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                  title='CSCE 883 Final Project: Supplementary Material', author='Sai Sruthi Velpula').build(story, onFirstPage=footer, onLaterPages=footer)
print('pending:', PENDING)
