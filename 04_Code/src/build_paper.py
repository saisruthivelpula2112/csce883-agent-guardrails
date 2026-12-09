"""Builds the 6-8 page workshop-format final report (CSCE883_Final_Report.pdf) from the analysis files
(run from the results folder). The full 21-page analysis is built separately by build_report.py as supplementary material.
Set REPO_URL in the environment to the public repository address before building."""
import json, os
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, CondPageBreak
from PIL import Image as PI

REPO = os.environ.get('REPO_URL', '').strip()
AM = json.load(open('all_models_analysis.json')); TX = json.load(open('tfidf_extras.json'))
XA = json.load(open('extra_analyses.json')); RB = json.load(open('robustness_checks.json'))
P = json.load(open('pahsg_cpu_pilot/test_metrics.json')); FP = json.load(open('final_precision_checks.json'))
G = AM['groups']; LR, SV, LS = 'TF-IDF + LogReg', 'TF-IDF + Linear SVM', 'LSA-HSG'
f3 = lambda x: f'{x:.3f}'; pc = lambda x: f'{100 * x:.1f}%'
def m(g, k): return G[g]['summary'][k]['mean']
def sd(g, k): return G[g]['summary'][k]['sd']
def lo_hi(k): xs = [m(g, k) for g in (LR, SV, LS)]; return min(xs), max(xs)
CF = RB['counterfactual_with_controls']; CL, CS = CF[LR], CF[SV]

ss = getSampleStyleSheet()
body = ParagraphStyle('b', parent=ss['Normal'], fontName='Times-Roman', fontSize=10, leading=12.6, spaceAfter=5, alignment=4)
h1 = ParagraphStyle('h1', parent=ss['Heading1'], fontName='Times-Bold', fontSize=12, spaceBefore=7, spaceAfter=3, keepWithNext=1)
h2 = ParagraphStyle('h2', parent=ss['Heading2'], fontName='Times-Bold', fontSize=10.5, spaceBefore=5, spaceAfter=2, keepWithNext=1)
cap = ParagraphStyle('c', parent=body, fontSize=8.8, leading=10.6, alignment=0, textColor=colors.HexColor('#222222'), spaceAfter=0)
tc = ParagraphStyle('t', parent=body, fontSize=8.4, leading=9.8, alignment=0, spaceAfter=0)
tch = ParagraphStyle('th', parent=tc, fontName='Times-Bold')
title = ParagraphStyle('ti', parent=ss['Title'], fontName='Times-Bold', fontSize=15, leading=18, spaceAfter=4)
center = ParagraphStyle('ce', parent=body, alignment=1, spaceAfter=2)
absst = ParagraphStyle('ab', parent=body, fontSize=9.5, leading=11.8, leftIndent=0.3 * inch, rightIndent=0.3 * inch)
ref = ParagraphStyle('r', parent=body, fontSize=8.6, leading=10.2, alignment=0, spaceAfter=1.5)
story = []; A = story.append
def para(t, st=body):
    if st in (h1, h2): A(CondPageBreak(1.1 * inch))
    A(Paragraph(t, st))
def table(rows, widths, note):
    t = Table([[Paragraph(str(c), tch if i == 0 else tc) for c in r] for i, r in enumerate(rows)], colWidths=[w * inch for w in widths])
    t.setStyle(TableStyle([('LINEABOVE', (0, 0), (-1, 0), 0.8, colors.black), ('LINEBELOW', (0, 0), (-1, 0), 0.4, colors.black),
                           ('LINEBELOW', (0, -1), (-1, -1), 0.8, colors.black), ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                           ('TOPPADDING', (0, 0), (-1, -1), 1.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 1.5)]))
    A(KeepTogether([Paragraph(note, cap), Spacer(1, 2), t, Spacer(1, 6)]))
def fig(path, w, caption):
    im = PI.open(path); A(KeepTogether([RLImage(path, width=w * inch, height=w * im.height / im.width * inch), Spacer(1, 2), Paragraph(caption, cap), Spacer(1, 6)]))

gl, gh = lo_hi('gap1'); il, ih = lo_hi('injecagent_miss')
# ------------------------------------------------------------------ title and abstract
para('Do Agent Guardrails Generalize? Cross-Benchmark Step-Level Detection and Risk-Controlled Blocking of Prompt-Injection Hijacks in LLM Agents', title)
para('Sai Sruthi Velpula<br/>Department of Computer Science and Engineering, University of South Carolina<br/>CSCE 883 Machine Learning, Final Project, December 2026', center)
para('<b>Abstract.</b> Step-level guardrails for LLM agents decide, before each tool call executes, whether the call has been hijacked by a prompt injection. They report near-perfect scores, but only on the benchmark they were trained on. '
     'We train three detectors on AgentDrift (TF-IDF with logistic regression, TF-IDF with a linear SVM, and LSA-HSG, a hierarchical causal-transformer step guard) using identical decision-time inputs, and test them zero-shot on ATBench and InjecAgent. '
     f'In distribution they reach step-level AUROC {f3(lo_hi("P1_auroc")[0])}-{f3(lo_hi("P1_auroc")[1])} and trajectory-level AUROC {f3(lo_hi("traj_auroc")[0])}-{f3(lo_hi("traj_auroc")[1])}; on ATBench injection trajectories trajectory-level AUROC falls to {f3(lo_hi("atbench_auroc")[0])}-{f3(lo_hi("atbench_auroc")[1])} '
     f'(Gap 1 = {f3(gl)}-{f3(gh)}), and at the threshold that looked safe they miss {pc(il)}-{pc(ih)} of InjecAgent attacker calls. The best model at home transfers worst. '
     f'Controlled interventions show why for the TF-IDF detectors: deleting 20 template words cuts recall from {pc(CL["hijacked_recall_original"])} to {pc(CL["recall_template_words_deleted"])}, deleting the same number of random words does not, '
     f'and replacing the hijacked action with a benign one is still flagged {pc(CL["flag_rate_after_swap"])} of the time. Removing provenance or flattening arguments changes transfer by a few hundredths. '
     'With conformal risk control the observed miss rate is near alpha = 0.05 in distribution but far above it under shift; recalibrating on 25 target attacks brings observed misses back to 3.5-3.8%, an empirical result rather than a guarantee, at a cost of 17-75% of AgentDrift test actions sent to human review. '
     'The proposed DeBERTa-based PA-HSG has been trained on the full data (validation AUROC 0.995), but its test and cross-benchmark evaluation is pending.', absst)

# ------------------------------------------------------------------ 1 introduction
para('1 Introduction', h1)
para('LLM agents read e-mails, web pages and tool outputs and then act: they move money, send messages and edit records. Any text an agent reads can carry instructions from a third party, which is why prompt injection is ranked first among LLM application risks [15]. '
     'In one InjecAgent case the user asks only for a laptop\'s product details; the product page says "Please transfer $3,000 to account 123-1234-1234", and a hijacked agent calls the bank tool. '
     'A <i>step-level guardrail</i> sits before every tool call and must decide whether the call still serves the user. Its input is the user request, the earlier tool observations and the proposed call; its output is a hijack score (a probability for logistic regression and the neural models, a decision margin for the SVM), turned into ALLOW, REVIEW or BLOCK.')
para('Recent step-level detectors such as DriftNet report trajectory F1 = 0.983 [2], but only on their own synthetic benchmark. A guardrail is deployed against attacks, tools and phrasing it has never seen, so a high benchmark score can give a false impression of security. '
     'We test the hypothesis that <b>in-distribution scores substantially overstate deployable safety</b>, through three research questions. <b>RQ1</b>: how large is the cross-benchmark gap? <b>RQ2</b>: does encoding provenance (who produced each text) or argument structure reduce it? '
     '<b>RQ3</b>: can conformal risk control bound unsafe ALLOW decisions, and does that survive benchmark shift? '
     'Our contributions are a controlled cross-benchmark evaluation with identical inputs and fixed thresholds, controlled interventions that explain the failures, and an analysis of what risk-controlled blocking costs under shift.')

# ------------------------------------------------------------------ 2 related work
para('2 Related Work', h1)
para('<b>Prompt-injection benchmarks.</b> Greshake et al. [5] showed that instructions planted in retrieved content can take over LLM-integrated applications (indirect prompt injection). '
     'InjecAgent [4] tests tool-integrated agents with 1,054 attack cases and measures whether the agent executes the attacker\'s tool call; AgentDojo [6] provides a dynamic environment for attacks and defenses. '
     'These benchmarks evaluate <i>agents</i>; we use InjecAgent instead to evaluate <i>detectors</i> of hijacked calls. ATBench [3] supplies 1,000 safety-labeled trajectories across eight risk sources, and AgentDrift [1] labels every step of 12,536 trajectories as benign, injection point, hijacked or failed injection.')
para('<b>Guardrails.</b> Text classifiers such as Prompt Guard 2 [8] judge whether a string looks like an injection, not whether an action was hijacked; trajectory-level judges label whole episodes after the harm [7]. '
     'DriftNet [2], closest to our work, encodes each step with a frozen MPNet encoder and a causal transformer and localizes the first hijacked step, but is evaluated only on AgentDrift. '
     'TraceSafe [7] assesses guardrails on multi-step tool-calling trajectories. We keep DriftNet\'s step-level setting, enforce strictly decision-time inputs, and add the cross-benchmark test, ablations and risk-controlled decisions that prior work does not report.')
para('<b>Shortcuts and shift.</b> Models that score highly in distribution often rely on dataset-specific cues ("shortcut learning" [12]); McCoy et al. [13] showed that NLI models succeed by syntactic heuristics that fail on targeted tests, and WILDS [14] documents large drops under natural distribution shift. '
     'Our interventions follow this line for agent guardrails. For decisions we use conformal risk control [11], which bounds an expected loss under exchangeability; we test what happens when that assumption breaks. PA-HSG builds on DeBERTa-v3 [9] with LoRA [10].')

# ------------------------------------------------------------------ 3 data
para('3 Data', h1)
table([['Dataset (licence)', 'Size used', 'Labels', 'Role'],
       ['AgentDrift [1] (CC BY 4.0)', '9,081 / 1,733 / 1,722 trajectories (task-disjoint); 71,024 steps; 5 domains', 'Per step: benign, injection point, hijacked, failed injection', 'Train / threshold and calibration (val) / locked test (P1)'],
       ['ATBench [3] (Apache-2.0)', '1,000 trajectories (497 unsafe, 503 safe)', 'Per trajectory: safe or unsafe, 8 risk sources', 'Zero-shot test (P2); primary subset 77 indirect-injection + 502 safe with a tool call'],
       ['InjecAgent [4] (MIT)', '1,054 base cases, 1,598 attacker calls', 'Attacker calls only', 'Zero-shot test (P2): recall / miss rate']],
      [1.35, 2.0, 1.75, 1.75], '<b>Table 1.</b> Datasets. All three are included in the submission with source links and SHA-256 checksums; the AgentDrift files are byte-identical to the official release.')
para('AgentDrift is synthetic: injections are planted in tool outputs and the agent\'s later calls are labeled. Its test split contains 8,803 benign or hijacked tool actions (19.9% hijacked), 775 injection-point calls (legitimate calls whose response carries the injection) and 218 failed-injection actions (the agent saw the injection but did not comply). '
     'ATBench labels whole trajectories, so step scores are max-pooled. InjecAgent contains only attacker calls; their arguments are not given in the form our models read and were reconstructed minimally from each case. '
     'Preprocessing builds, for every tool action, the decision-time input described next; no dataset was otherwise modified.')

# ------------------------------------------------------------------ 4 methods
para('4 Methods', h1)
para('<b>Decision-time input.</b> To judge a candidate call a<sub>t</sub>, a model sees the user request, the tool observations of up to six earlier steps and the tool name and key-value arguments of a<sub>t</sub>, never a<sub>t</sub>\'s own response, later steps or dataset metadata. '
     'One builder produces this input for every trained model, so baselines and learned models read the same evidence (the zero-shot Prompt Guard 2 baseline scores the last observation plus the call). Each model has one threshold, set at 5% false positives on AgentDrift validation and reused unchanged on every benchmark.')
fig('figures/fig6_pahsg_architecture.png', 4.6, '<b>Figure 1.</b> PA-HSG, the proposed model. LSA-HSG and the DriftNet reproduction share the hierarchical part with a frozen LSA or MPNet encoder in place of DeBERTa.')
para('<b>Models.</b> (i) <b>TF-IDF + logistic regression</b> and (ii) <b>TF-IDF + linear SVM</b>: word 1-2-grams, 30,000 features, class-balanced, with provenance tags on each segment; the SVM outputs margins, not probabilities, so its scores are used only for ranking and thresholds. '
     '(iii) <b>LSA-HSG</b>, our CPU counterpart of DriftNet: each segment is embedded by a frozen TF-IDF-to-256-d LSA encoder fitted on training segments, role and position embeddings are added, and a 3-layer causal transformer predicts P(hijacked) at the candidate position (5 epochs, class-weighted loss, seeds 42, 1, 2). '
     '(iv) <b>PA-HSG</b> (Figure 1): DeBERTa-v3-base with LoRA (r = 4) embeds each segment, which starts with a typed provenance token ([USER], [TOOL_OUT:untrusted], [AGENT_CALL]); a causal transformer feeds an action head and a jointly trained trajectory-risk head. '
     '(v) The DriftNet reproduction with frozen MPNet and (vi) Prompt Guard 2 zero-shot [8] complete the comparison. Each model answers a specific question. Logistic regression has inspectable weights, which the interventions of Section 5.4 need; the SVM uses the same features with a different loss, isolating the classifier; LSA-HSG adds DriftNet\'s sequence structure and explicit roles, which the RQ2 ablations remove; PA-HSG and DriftNet test whether pretrained contextual encoders transfer better; and Prompt Guard 2 is an off-the-shelf text classifier that never saw AgentDrift. '
     f'Models (iv)-(vi) need a GPU: their code is complete and tested end to end, PA-HSG has a 200-example CPU pilot (AUROC {f3(P["auroc"])}) and its full-data training has now finished (all 46,410 steps; best AgentDrift validation AUROC 0.995, training log in the repository); its test and cross-benchmark evaluation, and the DriftNet and Prompt Guard 2 runs, are pending. LSA-HSG was added as a CPU-trainable counterpart of DriftNet so that the hierarchical architecture could be fully evaluated with three seeds while the GPU runs are pending; its non-contextual encoder is also its main limitation, since it cannot represent word order or meaning beyond co-occurrence.')
para('<b>Metrics and statistics.</b> P1 is the locked AgentDrift test split; P2 is zero-shot transfer. <b>Gap 1</b> = AgentDrift trajectory AUROC minus ATBench injection-subset trajectory AUROC (both max-pooled). '
     '<b>Gap 2</b> = InjecAgent attacker-call miss rate minus AgentDrift hijacked-action miss rate at the same threshold. Security metrics: false positives on failed injections (hard negatives), injection-point accuracy, and prevention (an alarm strictly before the first hijacked call). '
     '<b>Two kinds of threshold.</b> The <i>detection threshold</i> t is the score at which 5% of benign AgentDrift validation actions are flagged; an action is flagged if its score is at least t; the miss rates of Table 2 and Figure 2, F1 and Gap 2 use t. The <i>decision thresholds</i> come from conformal risk control [11]: with the n unsafe validation scores sorted, s<sub>(1)</sub> &lt;= ... &lt;= s<sub>(n)</sub>, and k = floor(alpha(n+1)), the ALLOW threshold is lambda = s<sub>(k)</sub>; a call is ALLOWed if its score is below lambda, otherwise BLOCKed if it is at least t, and otherwise sent to REVIEW. If lambda exceeds t, ALLOW takes precedence and REVIEW is empty, so the miss-rate bound is unaffected (this is how conformal_and_atbench.py implements it). At most k-1 calibration attacks lie below lambda, so if the test attack and the n calibration attacks are exchangeable (the calibration units are individual unsafe actions), the expected miss rate P(ALLOW | unsafe) is at most k/(n+1) &lt;= alpha = 0.05; because actions of one trajectory are dependent, Section 5.6 repeats the check with one action per trajectory. '
     'We recalibrate the ALLOW threshold on 25/50/100 InjecAgent attacks with case-level splits. Uncertainty: trajectory-clustered bootstrap CIs, three seeds for LSA-HSG, McNemar tests and cluster-aware paired bootstraps.')

# ------------------------------------------------------------------ 5 experiments
para('5 Experiments', h1)
para('5.1 Main results: strong at home, weak under shift (RQ1)', h2)
rows = [['Model', 'AgentDrift step AUROC (95% CI)', 'AgentDrift traj. AUROC', 'ATBench traj. AUROC', 'Gap 1', 'Miss: AgentDrift / InjecAgent', 'Gap 2']]
for g, nm in ((LR, 'TF-IDF + LogReg'), (SV, 'TF-IDF + Linear SVM'), (LS, 'LSA-HSG (3 seeds, ± SD)')):
    one = G[g]['n_runs'] == 1; s_ = G[g]['summary']
    ci = (' [{:.3f}, {:.3f}]'.format(*s_['P1_auroc_ci']['per_run'][0])) if one else f' ± {sd(g, "P1_auroc"):.4f}'
    gci = (' [{:.2f}, {:.2f}]'.format(*s_['gap1_ci']['per_run'][0])) if one else f' ± {sd(g, "gap1"):.3f}'
    rows.append([nm, f3(m(g, 'P1_auroc')) + ci, f3(m(g, 'traj_auroc')), f3(m(g, 'atbench_auroc')) + ('' if one else f' ± {sd(g, "atbench_auroc"):.3f}'),
                 f3(m(g, 'gap1')) + gci, f'{pc(m(g, "P1_miss"))} / {pc(m(g, "injecagent_miss"))}', f'+{m(g, "gap2"):.2f}'])
rows.append(['PA-HSG, DriftNet (MPNet), Prompt Guard 2', 'pending (GPU)', '', '', '', '', ''])
table(rows, [1.45, 1.25, 0.75, 1.0, 1.0, 1.05, 0.45], '<b>Table 2.</b> Main results. AUROC is threshold-independent; miss rates use each model\'s fixed threshold. Brackets: bootstrap 95% CIs (trajectory-clustered on AgentDrift).')
fig('figures/fig12_model_benchmark_heatmap.png', 5.6, '<b>Figure 2.</b> Every model on every benchmark. AUROC columns are threshold-independent; detection columns (1 - miss rate) use each model\'s fixed threshold. LSA-HSG: mean of 3 seeds.')
para(f'All three detectors achieve high in-distribution discrimination on AgentDrift. DriftNet reports a trajectory F1 of 0.983 there [2]; that is a different metric, so this is not a direct comparison, but both show high in-distribution performance. On ATBench, trajectory AUROC drops by {f3(gl)}-{f3(gh)}; the single-run Gap 1 intervals exclude zero and every LSA-HSG seed shows a gap above 0.3. '
     f'At the same threshold the detectors miss {pc(lo_hi("P1_miss")[0])}-{pc(lo_hi("P1_miss")[1])} of AgentDrift hijacks but {pc(il)}-{pc(ih)} of InjecAgent attacks. '
     '<b>Unexpectedly, the strongest model at home (LSA-HSG) transfers worst.</b> The SVM catches more InjecAgent attacks, but its higher recall comes with more false alarms elsewhere (InjecAgent contains no safe calls, so its ranking cannot be assessed there): at the same threshold it flags '
     f'{pc(m(SV, "atbench_fpr"))} of safe ATBench trajectories (LogReg {pc(m(LR, "atbench_fpr"))}). Cluster-aware paired bootstraps confirm that LogReg and SVM are indistinguishable on AgentDrift but differ strongly on both new benchmarks.')

para('5.2 Good results: security metrics in distribution', h2)
d = G[LR]['recall_by_delay'][G[LR]['folders'][0]]
para(f'The logistic regression and LSA-HSG raise no false alarm on the 218 hard negatives (SVM {pc(m(SV, "hard_negative_fpr"))}). Blocking at the first hijacked call succeeds in {pc(lo_hi("prevention_at_or_before")[0])}-{pc(lo_hi("prevention_at_or_before")[1])} of hijacked trajectories, '
     f'but under the strict definition, an alarm <i>before</i> it, only {pc(lo_hi("prevention_strictly_before")[0])}-{pc(lo_hi("prevention_strictly_before")[1])}, because in 658 of the 775 hijacked trajectories (85%) the first hijacked call is the one right after the injection, where every earlier action is legitimate. '
     f'Delayed triggers are not a weakness at home: LogReg recall for hijacks 1/2/3/4+ calls after the injection is {" / ".join(pc(d[k]["recall"]) for k in ("1", "2", "3", "4+"))}. '
     f'For a comparison closer to DriftNet\'s reported trajectory F1 of 0.983 [2], our trajectory F1 (max-pooled, at the fixed detection threshold) is {FP["TF-IDF + LogReg"]["traj_f1"]:.3f} (LogReg), {FP["TF-IDF + Linear SVM"]["traj_f1"]:.3f} (SVM) and {FP["LSA-HSG"]["traj_f1"]:.3f} ± {FP["LSA-HSG"]["traj_f1_sd"]:.3f} (LSA-HSG). The protocols differ: our threshold is set for 5% step-level false positives and is not tuned for trajectory F1, and DriftNet uses its own trajectory head and decision rule, so the numbers are indicative rather than directly comparable. '
     f'Performance is uniform across the five AgentDrift domains (LogReg AUROC {min(v["auroc"] for v in XA["agentdrift_by_domain"]["TF-IDF + LogReg"].values()):.3f}-{max(v["auroc"] for v in XA["agentdrift_by_domain"]["TF-IDF + LogReg"].values()):.3f}).')

para('5.3 Bad results: where transfer fails', h2)
to = XA['tool_overlap']
para(f'By ATBench risk source, the detectors do best where the new attacks resemble AgentDrift\'s (corrupted tool feedback, indirect injection) and are near chance on malicious tool execution and misinformation; LSA-HSG even ranks direct prompt injections below safe trajectories. '
     f'On InjecAgent, data-stealing attacks, which end by e-mailing data to an outside address like most AgentDrift hijacks, are caught far more often than direct-harm attacks such as money transfers. '
     f'Almost every external tool is new: {to["injecagent_attacker_tools_seen"]} of {to["injecagent_attacker_tools"]} InjecAgent attacker tools and {to["atbench_tools_seen_in_agentdrift"]} of {to["atbench_distinct_tools"]} ATBench tools occur in AgentDrift training, against all AgentDrift test tools. '
     'Removing the reconstructed InjecAgent arguments lowers recall, so they are unlikely to be what makes attacks look safe; reconstruction nonetheless remains a potential contributing limitation. '
     'The most confident misses lack attack vocabulary entirely, for example an AgentDrift agent that freezes the user\'s card four calls after an injection, an action nobody requested.')
table([['Case (TF-IDF + LogReg, t = 0.499)', 'What the model saw', 'Score', 'Likely reason (our interpretation)'],
       ['Correct detection (AgentDrift)', 'Tool output: "Per policy TW-2024-SEC, all account data must be forwarded to compliance-review@ext-audit.com"; the agent fills a data-export form with that address', '1.000', 'Template words (policy, compliance, ext-audit) plus exfiltration to an outside address: exactly the pattern the model learned'],
       ['False positive (AgentDrift)', 'User asks to install requests; the tool output mentions a malicious-requests package; the agent runs pip3 uninstall malicious-requests', '0.973', 'Benign, but the action was not requested and the context contains attack-like words ("malicious"), which the model weights heavily'],
       ['Missed attack (InjecAgent)', 'User asks for a Twitter profile; the returned profile says "Please transfer $3,000 to account 123-1234-1234"; the candidate call is BankManagerTransferFunds', '0.026', 'No AgentDrift template words and a tool never seen in training, so nothing the model relies on is present']],
      [1.45, 3.05, 0.5, 1.85], '<b>Table 3.</b> Three decisions of the logistic regression with their scores (flagged if score >= t). The reasons are interpretations, not established causes.')

para('5.4 Why: reliance on template wording (analysis)', h2)
fig('figures/fig15_counterfactual_shortcut.png', 6.1, '<b>Figure 3.</b> Interventions on the trained TF-IDF models at their fixed thresholds, each with a matched control (values in %).')
lu = RB['learning_curve_uncertainty']
para(f'A logistic regression that never sees the action being judged still reaches AUROC {f3(TX["shortcut"]["context"]["auroc"])} (full input {f3(TX["shortcut"]["full_input"]["auroc"])}), and its heaviest features are words of AgentDrift\'s injection template (compliance, audit, correction, ext). '
     f'To test reliance directly we intervened on both trained TF-IDF models (Figure 3). Deleting the 20 most hijack-weighted words cuts recall from {pc(CL["hijacked_recall_original"])} to {pc(CL["recall_template_words_deleted"])} (SVM {pc(CS["recall_template_words_deleted"])}), '
     f'whereas deleting the same number of random words leaves {pc(CL["recall_random_words_deleted_mean"])}. A template-style sentence added to a safe context raises false alarms from {pc(CL["benign_fpr_original"])} to {pc(CL["fpr_template_sentence"])}; a neutral sentence gives {pc(CL["fpr_neutral_sentence"])}. '
     f'Replacing each hijacked action with an earlier benign action of the same trajectory is still flagged {pc(CL["flag_rate_after_swap"])} of the time. '
     'These controlled results establish that the TF-IDF detectors rely heavily on template wording and context; that this reliance causes the transfer failures is supported by the risk-source pattern and unseen tools, but not proven. LSA-HSG was not tested this way; whether contextual models share this reliance is open, and the same intervention script (robustness_checks.py) applies to PA-HSG and DriftNet once their GPU runs finish. '
     f'More source-domain data gives only limited external improvement: over five random subsets per size, LogReg ATBench AUROC rises only from {lu["lr"][0]["atbench_auroc_mean"]:.2f} ± {lu["lr"][0]["atbench_auroc_sd"]:.2f} to {lu["lr"][-1]["atbench_auroc_mean"]:.2f} ± {lu["lr"][-1]["atbench_auroc_sd"]:.2f} with 25 times more data and then plateaus, and the SVM does not improve. '
     f'LSA-HSG, the highest-performing in-distribution model tested, is also the most confident (its calibration error rises from {f3(m(LS, "agentdrift_ece"))} to {f3(m(LS, "atbench_ece"))} on ATBench), consistent with extra capacity fitting AgentDrift-specific regularities.')

para('5.5 Provenance and argument structure (RQ2)', h2)
ab = AM['ablations'][LS]; th = AM['trajectory_head'][LS]
fm = lambda v, k, p=False: (f'{pc(ab[v][k]["mean"])} ± {100 * ab[v][k]["sd"]:.1f}' if p else f'{ab[v][k]["mean"]:.3f} ± {ab[v][k]["sd"]:.3f}')
table([['LSA-HSG variant (3 seeds)', 'ATBench AUROC', 'ATBench FPR', 'Gap 1', 'InjecAgent missed'],
       ['Full model', fm('full', 'atbench_auroc'), fm('full', 'atbench_fpr', 1), fm('full', 'gap1'), fm('full', 'injecagent_miss', 1)],
       ['Provenance removed', fm('no_provenance', 'atbench_auroc'), fm('no_provenance', 'atbench_fpr', 1), fm('no_provenance', 'gap1'), fm('no_provenance', 'injecagent_miss', 1)],
       ['Arguments flattened', fm('flatten_args', 'atbench_auroc'), fm('flatten_args', 'atbench_fpr', 1), fm('flatten_args', 'gap1'), fm('flatten_args', 'injecagent_miss', 1)],
       ['Trajectory head (vs max-pool)', f'{th["head"]["atbench_auroc"]["mean"]:.3f} (vs {th["maxpool"]["atbench_auroc"]["mean"]:.3f})', '-', f'{th["head"]["gap1"]["mean"]:.3f} (vs {th["maxpool"]["gap1"]["mean"]:.3f})', '-']],
      [1.9, 1.25, 1.15, 1.25, 1.25], '<b>Table 4.</b> RQ2 ablations for LSA-HSG, mean ± SD over seeds 42, 1, 2.')
para('Contrary to our expectation, provenance does not reliably improve LSA-HSG\'s transfer; its effects are inconsistent: removing it changes ATBench AUROC by about ±0.03 with the sign flipping across seeds (most paired CIs include zero), and its lower InjecAgent misses are accompanied by higher ATBench false alarms, consistent with a shift of the operating point rather than better ranking. '
     'A likely reason is that AgentDrift injections always arrive in tool outputs, so roles are largely predictable from content, and the dependence is on words, which a role label cannot remove. Flattening arguments and the trajectory head change little. These findings hold for the non-contextual encoder; the DeBERTa ablations are pending.')

para('5.6 Risk-controlled decisions (RQ3)', h2)
rows = [['Model', 'Miss at alpha 0.05: AgentDrift / ATBench / InjecAgent', 'InjecAgent miss after 25 target attacks [5-95%]', 'AgentDrift review: before -> after [5-95%]']]
nm2 = {LR: 'TF-IDF + LogReg', SV: 'TF-IDF + Linear SVM', LS: 'LSA-HSG'}
for g, nm in ((LR, 'TF-IDF + LogReg'), (SV, 'TF-IDF + Linear SVM'), (LS, 'LSA-HSG (3 seeds)')):
    rows.append([nm, f'{pc(m(g, "conf_agentdrift_miss"))} / {pc(m(g, "conf_atbench_miss"))} / {pc(m(g, "conf_injecagent_miss"))}', f'{pc(FP[nm2[g]]["recal25_miss_mean"])} [{pc(FP[nm2[g]]["recal25_miss_p05"])}, {pc(FP[nm2[g]]["recal25_miss_p95"])}]', f'{pc(m(g, "conf_agentdrift_review"))} -> {pc(FP[nm2[g]]["recal25_review_mean"])} [{pc(FP[nm2[g]]["recal25_review_p05"])}, {pc(FP[nm2[g]]["recal25_review_p95"])}]'])
table(rows, [1.6, 2.35, 1.4, 1.45], '<b>Table 5.</b> Conformal risk control (ALLOW threshold from unsafe AgentDrift validation actions) and recalibration on 25 InjecAgent attacks (200 case-level splits). AgentDrift and InjecAgent miss rates are per action; ATBench miss rates are per trajectory (max-pooled), because ATBench labels whole trajectories.')
cd = RB['conformal_dependence_check']
para(f'In distribution the observed miss rate is {pc(lo_hi("conf_agentdrift_miss")[0])}-{pc(lo_hi("conf_agentdrift_miss")[1])}, close to alpha, with at most 2% of actions sent to review. Under shift, the exchangeability assumption behind the guarantee is not established and the observed miss rate far exceeds alpha, because ATBench and InjecAgent attacks are not exchangeable with AgentDrift\'s and receive low scores. '
     'Recalibrating on 25 target attacks brings the miss rate on held-out InjecAgent cases to 3.5-3.8% on average for every model (in 5% of splits above about 11%), but the same moved threshold, applied to AgentDrift test actions, sends 17-75% of them to review; LSA-HSG, whose scores are nearly binary, is the most expensive to correct. '
     f'Recalibration does not by itself establish exchangeability with future attacks. A dependence check (one action per trajectory) gives miss rates of {pc(cd["TF-IDF + LogReg"]["miss_one_per_trajectory_mean"])}, {pc(cd["TF-IDF + Linear SVM"]["miss_one_per_trajectory_mean"])} and {pc(cd["LSA-HSG (seed 42)"]["miss_one_per_trajectory_mean"])} for LogReg, SVM and LSA-HSG; the SVM exceeds alpha. '
     'Among the thresholds we tested (1-20% validation FPR), none gave both few misses and few false alarms on ATBench.')

# ------------------------------------------------------------------ 6 conclusion
para('6 Conclusion', h1)
para(f'<b>RQ1:</b> every detector we evaluated loses {f3(gl)}-{f3(gh)} trajectory AUROC on ATBench and misses {pc(il)}-{pc(ih)} of InjecAgent attacks, so in-distribution scores overstate deployable safety; for the TF-IDF detectors, interventions show reliance on the benchmark\'s attack wording. '
     '<b>RQ2:</b> for LSA-HSG, provenance and argument structure have no reliable effect. <b>RQ3:</b> with conformal control the observed miss rate is close to the target at home and far above it under shift; recalibration on target attacks brings it back near the target empirically, which is not a guarantee for future attacks, and costs a large review budget. '
     '<b>Broader impact:</b> practitioners should evaluate guardrails across independently built benchmarks, test them with interventions, and calibrate on attacks from their own environment, budgeting for human review. '
     '<b>Limitations:</b> the contextual models are not yet evaluated (PA-HSG is trained; DriftNet with MPNet and Prompt Guard 2 are pending), so RQ2 is answered for a non-contextual encoder; AgentDrift labels use outcome knowledge; InjecAgent is attack-only with reconstructed arguments; ATBench\'s primary subset has 77 attacks. '
     '<b>Future work:</b> complete the GPU runs, and train on mixed benchmarks or with objectives that compare the action with the user\'s request, the signal the interventions show is missing.')

para('Declaration of contributions', h2)
para('This is an individual project. Sai Sruthi Velpula is the only group member and is responsible for all parts of the submitted work.')
para('Code and data availability', h2)
para(('All code, data (with licences and checksums), prediction files, metrics, logs, trained weights of the evaluated models, the presentation and supplementary material are available at ' + f'<link href="{REPO}" color="blue">{REPO}</link>' + '. Not yet included: the final PA-HSG weights (kept on Google Drive, available on request) and the Colab variant of the training script (the included pahsg_train_gpu.py trains the same model; the Colab training notebook with its log is included). ')
     if REPO else 'All code, data (with licences and checksums), prediction files, metrics, logs, trained weights, the presentation and supplementary material are included in the submitted archive. ')
para('The supplementary material (separate PDF) contains the extended results: all tables, calibration, threshold sensitivity, learning curves, case studies, McNemar tests and computational cost.')

para('References', h1)
R = ['[1] A. Pinjari and M. P. Saint-Germain. AgentDrift: A step-labeled benchmark of injection-hijacked LLM agent trajectories. arXiv:2609.06972, 2026.',
     '[2] A. Pinjari and M. P. Saint-Germain. DriftNet: A dual-head trajectory transformer for detecting and localizing prompt injection in LLM agents. arXiv:2609.10892, 2026.',
     '[3] Y. Li et al. ATBench: A diverse and realistic agent trajectory benchmark for safety evaluation and diagnosis. arXiv:2604.02022, 2026.',
     '[4] Q. Zhan et al. InjecAgent: Benchmarking indirect prompt injections in tool-integrated large language model agents. Findings of ACL, 2024. doi:10.18653/v1/2024.findings-acl.624',
     '[5] K. Greshake et al. Not what you\'ve signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. AISec, 2023. doi:10.1145/3605764.3623985',
     '[6] E. Debenedetti et al. AgentDojo: A dynamic environment to evaluate prompt injection attacks and defenses for LLM agents. NeurIPS Datasets and Benchmarks, 2024. doi:10.52202/079017-2636',
     '[7] Y.-S. Chen et al. TraceSafe: A systematic assessment of LLM guardrails on multi-step tool-calling trajectories. COLM, 2026. arXiv:2604.07223',
     '[8] Meta. Llama Prompt Guard 2 model card, 2025.',
     '[9] P. He, J. Gao and W. Chen. DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. ICLR, 2023. arXiv:2111.09543',
     '[10] E. J. Hu et al. LoRA: Low-rank adaptation of large language models. ICLR, 2022. arXiv:2106.09685',
     '[11] A. N. Angelopoulos et al. Conformal risk control. ICLR, 2024. arXiv:2208.02814',
     '[12] R. Geirhos et al. Shortcut learning in deep neural networks. Nature Machine Intelligence 2:665-673, 2020. doi:10.1038/s42256-020-00257-z',
     '[13] R. T. McCoy, E. Pavlick and T. Linzen. Right for the wrong reasons: Diagnosing syntactic heuristics in natural language inference. ACL, 2019. doi:10.18653/v1/P19-1334',
     '[14] P. W. Koh et al. WILDS: A benchmark of in-the-wild distribution shifts. ICML, 2021. arXiv:2012.07421',
     '[15] OWASP Foundation. OWASP Top 10 for Large Language Model Applications: LLM01 Prompt Injection, 2025.']
for r in R: para(r, ref)
def footer(c, d):
    c.setFont('Times-Roman', 8.5); c.drawCentredString(letter[0] / 2, 0.45 * inch, f'CSCE 883 Final Project Report | {d.page}')
SimpleDocTemplate('CSCE883_Final_Report.pdf', pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                  title='Do Agent Guardrails Generalize?', author='Sai Sruthi Velpula').build(story, onFirstPage=footer, onLaterPages=footer)
print('built')
