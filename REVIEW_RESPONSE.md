# Response to the improvement list (35 items)

Status: **Done** = completed with verified results; **Code ready** = implemented and tested end to end on CPU, GPU run pending (never reported as a result).
Report sections refer to `01_Report/CSCE883_Final_Report.pdf`; slides to `02_Presentation/CSCE883_Final_Presentation.pptx`.

| # | Item | Status | Where |
|---|---|---|---|
| 1 | Tier 1 and Tier 2 commitments | Tier 1 done except full PA-HSG evaluation; Tier 2 done for TF-IDF/LSA-HSG; GPU parts code ready | Report §4; `METRICS_AND_PROPOSAL_COMPLIANCE.md` |
| 2 | Full-data DeBERTa PA-HSG training | Code ready (32,600 / 46,410 steps; resume cell) | `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` step 7 |
| 3 | PA-HSG on AgentDrift, ATBench, InjecAgent | Code ready (`pahsg_cross_benchmark_eval.py`, tested with saved LoRA weights) | notebook steps 3 and 7 |
| 4 | PA-HSG Gap 1 and Gap 2 | Computed automatically once step 3/7 runs | `score_report.py`, `all_models_analysis.py` |
| 5 | DriftNet with MPNet | Code ready, 3 seeds | notebook step 4 |
| 6 | Prompt Guard 2 zero-shot | Code ready (needs Meta licence acceptance) | notebook step 5 |
| 7 | Provenance and argument ablations with PA-HSG | Code ready (`pahsg_train_gpu.py --no-provenance / --flatten-args`, 3 seeds); done for LSA-HSG | notebook step 6; Report §5.6, Table 7/7b |
| 8 | PA-HSG trajectory-risk head | Implemented in `pahsg_train_gpu.py` (trained jointly in every PA-HSG run); done and evaluated for LSA-HSG | Report Table 4b |
| 9 | 3-5 seeds for learned models | Done for LSA-HSG and all its variants (42, 1, 2); code ready for DriftNet and PA-HSG | `all_models_analysis.json` |
| 10 | Consistent inputs, fair comparisons | Done: every model uses the same builder (6 observations); TF-IDF primary results re-run on it; 3-observation kept as sensitivity | Report §3, §5.3 |
| 11 | Why the problem matters | Done | Report §1 "Why this problem matters"; slide 2 |
| 12 | Comprehensive results across models and benchmarks | Done for all trained models; GPU rows marked pending | Report Tables 2-10, Figure 12 |
| 13 | Successful and unsuccessful findings | Done | Slides 5-13 (good: 5-6, bad: 7-9, analysis: 10-13); Report §5-7 |
| 14 | Why near-perfect in distribution but failure under shift | Done: shortcut ablation, interventions, unseen tools, learning curves, score shift | Report §5.5|
| 15 | Shortcut analysis, evidence vs causal | Done: three counterfactual interventions; explicit "established vs supported" statement | Report §5.5, Figure 15|
| 16 | Attack types, domains, unseen tools, delayed triggers | Done | Report Tables 3, 3b, 3c, Figures 9-10, §5.4 |
| 17 | Successful detections, false positives, missed attacks | Done | Report Table 6, Table 3b|
| 18 | Explain ablation results | Done (paired CIs and mechanisms) | Report §5.6|
| 19 | Learning curves, threshold sensitivity | Done | Report Figures 13-14 |
| 20 | AUROC, AUPRC, F1, recall, FPR, miss, calibration | Done for every benchmark where labels allow | Report Tables 2-5, 9 |
| 21 | CIs, seed variation, paired tests | Done: bootstrap CIs, mean ± SD over seeds, McNemar for every pair on every benchmark, paired ablation CIs | Report Tables 2, 4, 7, 10 |
| 22 | Conformal assumptions, shift failure, review trade-off | Done | Report §5.7|
| 23 | Efficiency and deployment | Done (measured CPU latency, exact parameter counts) | Report §5.9, Table 11|
| 24 | Explicit answers to RQ1-RQ3 | Done | Report §6|
| 25 | Discussion, limitations, interpretation | Done | Report §7-8 |
| 26 | Every number from actual output | Done: report and slides read numbers only from result files; clean reproduction check | `05_Results/`, `REPRODUCIBILITY.md` |
| 27 | Complete executable code incl. GPU script | Done for all code in this project, including the new GPU script `pahsg_train_gpu.py`. `project_train_colab_v2.py` is on your Google Drive and must be copied into `04_Code/pahsg/` | `04_Code/README.md` |
| 28 | Checkpoints, LoRA adapters, weights | TF-IDF and LSA-HSG weights included; PA-HSG weights packed by the notebook (`gpu_results.zip`) | `07_Models/README.md` |
| 29 | Data accessibility, licences, checksums, preprocessing | Done; AgentDrift verified byte-identical to the official release | `08_Data/README.md`, `DATASETS.md` |
| 30 | Reproducibility: dependencies, configs, seeds | Done | `REPRODUCIBILITY.md`, `requirements.txt` |
| 31 | Clean-environment verification | Done (QUICK pipeline from an empty folder) | `05_Results/analysis/clean_reproduction_check.json` |
| 32 | Updated report | Done | `01_Report/` |
| 33 | Updated presentation | Done (15 slides, about 1 minute each) | `02_Presentation/` |
| 34 | About 70% of time on results and analysis | Done: 10 of 15 slides are results or analysis (slides 4-13) | `02_Presentation/` |
| 35 | Four deliverables | Done | `DELIVERABLES.md` |

## Corrections made after the second review (submission 10)

| Issue raised | Correction |
|---|---|
| Review cost after recalibration stated as 35-38% for TF-IDF | Corrected to 25.7% (LogReg), 16.7% (SVM), 75.3% (LSA-HSG); every slide number is now read from `02_Presentation/nums3.json`, built from the result files |
| LogReg AUROC CI ended at 0.992 on a slide | Corrected to [0.987, 0.991] (from the results file) |
| "Every CI excludes zero" for Gap 1 | Bootstrap CIs given for the single-run models; LSA-HSG reported with its 3-seed range and SD |
| Reconstructed InjecAgent arguments | Stated as a limitation; removing them lowers recall, so they are not the cause of the misses |
| "Thresholds cannot fix it" | Limited to the tested thresholds (1-20% validation FPR) |
| Provenance finding generalised | Titles and text now say LSA-HSG; DeBERTa test pending |
| Home vs external miss rates mixed across models | Each comparison now uses the same model in both columns |
| Architecture diagram lacked the trajectory head | Figure 6 redrawn with both heads and the joint loss |
| "1,953 unseen ATBench tools" | Corrected: 1,945 of 1,953 never occur in AgentDrift |
| Very small McNemar p-values | Added trajectory- and case-clustered paired bootstrap comparisons (Report Table 10b) |
| Shortcut conclusion generalised to all detectors | Limited to the two TF-IDF models that were tested by intervention |
| Random-word controls | Added: random deletion keeps recall at 91.3% (vs 53.0% for template words); a neutral sentence gives 3.1% false alarms (vs 35.9%); SVM shows the same pattern |
| Learning-curve uncertainty | 5 random subsets per size; LogReg ATBench AUROC rises modestly (0.72 to 0.77) and plateaus; SVM does not improve. The earlier word "flat" was corrected |
| Conformal dependence | One action per trajectory: miss 5.3% (LogReg), 8.5% (SVM, above alpha), 4.1% (LSA-HSG); reported |
| Slide count | Presentation reduced to 15 slides |

Code: `04_Code/src/robustness_checks.py` -> `05_Results/analysis/robustness_checks.json`.

## Corrections made after the third review (submission 11)

| Issue raised | Correction |
|---|---|
| Step-level vs trajectory-level AUROC | Abstract, discussion and conclusion now name the level (AgentDrift step AUROC and trajectory AUROC; ATBench trajectory AUROC; Gap 1 is trajectory vs trajectory) |
| Identical-input claim vs Prompt Guard 2 | Report §3, slide 3 and docs: identical for every trained model; Prompt Guard 2 (zero-shot, 512-token limit) scores the last observation plus the candidate call |
| Reconstructed InjecAgent arguments | Report and slide 8: removing them lowers recall, which does not rule out reconstruction as a contributing factor; listed as a limitation |
| Slide 8 said most attacks were missed | Title now "39.9-87.9% of InjecAgent attacks missed"; report conclusion and discussion use the range |
| Recalibration and exchangeability | Report §5.7: recalibration does not by itself establish exchangeability with future attacks |
| SVM conformal exceedance explained by calibration | Report §5.7: conformal thresholds depend only on score ranks, so poor calibration alone would not explain it; dependence and single-split variability named instead |
| Limitation 7 named a single TF-IDF model | Now both TF-IDF models; LSA-HSG not tested by intervention |
| README summaries outdated | Shortcut, learning-curve and statistics summaries updated to the controlled experiments |
| Figure numbering | Figures renumbered 1-15 in order of appearance; the model x benchmark heatmap added to the report |
| Architecture backup slide | `02_Presentation/CSCE883_Backup_Slides.pptx` (architecture and metric definitions), kept separate so the talk stays at 15 slides |

## Round 12: official course requirements and review (93/100)

| Request | Change |
|---|---|
| Report must be 6-8 pages in workshop format with the course sections | New 6-page `CSCE883_Final_Report.pdf` (`build_paper.py`). Sections: Abstract, 1 Introduction, 2 Related Work, 3 Data, 4 Methods, 5 Experiments (good results, bad results, analysis, RQ2, RQ3), 6 Conclusion (broader impact, limitations, future work), References |
| Related Work section | Added, with 15 references; DOIs and arXiv IDs checked |
| Extended results in a separate file | The former 21-page report becomes `CSCE883_Supplementary_Material.pdf` (`build_supplementary.py`) |
| Declaration of contributions | Added to the report, the supplementary cover and README.md |
| Public repository link in the report | This folder is set up as the repository (README.md, .gitignore, PUSH_TO_GITHUB.md). The report prints the link once it is rebuilt with `REPO_URL` set. The student still has to create the GitHub repository |
| Presentation: 10 minutes, 12-15 slides, required sections | 15 slides in the course order: problem statement and input/output (1-2), technical challenges (3, new), related work (4, new), approach and results (5-13; previously reported DriftNet F1 0.983 compared on slide 7; unexpected results on slides 8 and 12), broader impact, lessons, limitations and future work (14), conclusion (15). Notes cut to about 1,100 words |

## Round 13: review of submission 13 (96/100)

| Correction requested | Change |
|---|---|
| Repository URL in the report and on the supplementary cover | Still needs the student to create the repository (`PUSH_TO_GITHUB.md`). Until it exists, neither PDF claims a link exists: the report says the materials are in the submitted archive. Rebuilding with `REPO_URL` set puts the link in both PDFs |
| Slide 15 notes claimed a public repository | Now says the code, data and logs are included with the submission |
| Slide 7: "reproduce near-perfect performance" | Retitled "Good results: high in-distribution performance". Slide 7 and report section 5.1 now say DriftNet's trajectory F1 is a different metric, so the comparison is not direct |
| Verify 658/775 | Verified: in 658 of the 775 hijacked test trajectories, the first hijacked call comes right after the injection (`04_Code/src/verify_prevention_counts.py`; 84.9%). Each of the 658 delay-1 actions belongs to a different trajectory. The wording now says "trajectories" in the slides, report and supplementary |
| Slide 9 notes: "SVM catches more only because" | Now: "The SVM's higher recall comes with more false alarms" |
| Slide 10: "risk control holds" | Retitled "Observed misses: near target at home, far above it under shift". Recalibration is described as an empirical result, not a guarantee, in the slides, notes, figure 5 title, abstract, conclusion and supplementary |
| Slide 12: "more data does not help" | Retitled "Unexpected: more source data gives limited ATBench gains" |
| Slide 13: small CI text | Increased from 12 to 15 pt, one line per ablation |
| Scores vs calibrated probabilities (SVM) | The report (Introduction and Methods) and slide 2 say the output is a score: a probability for LogReg and the neural models, a margin for the SVM. SVM scores are used only for ranking and thresholds |
| Training script and logs | Added `05_Results/logs/`: the run log, the cells with their outputs, and the environment lock. The GPU training code is in `04_Code/src/pahsg_train_gpu.py` and `04_Code/pahsg/`. The Colab script `project_train_colab_v2.py` lives on the student's Google Drive and was never uploaded |

## Round 14: review "Improvements required to target 100/100"

| Item | Change |
|---|---|
| Abstract: compare like with like | Now gives the AgentDrift trajectory AUROC (0.968-0.987) next to the ATBench trajectory AUROC |
| "More data does not fix it" | Now "More source-domain data gives only limited external improvement" |
| "Most capable model" | Now "the highest-performing in-distribution model tested", in the report and the slide 12 notes |
| "Only by raising false alarms" (provenance) | Now "accompanied by higher ATBench false alarms", in the report and the slide 13 notes |
| "Normal AgentDrift actions" | Now "AgentDrift test actions": the review rate is computed over all eligible test actions, not only benign ones (`all_models_analysis.py`) |
| "The guarantee breaks under shift" | Now: the exchangeability assumption is not established under shift, and the observed miss rate far exceeds alpha |
| Availability statement | Now states what is not included: the final PA-HSG weights (the GPU run is unfinished) and the Colab variant of the training script |
| Why LSA-HSG | Methods now explains that it is a CPU-trainable DriftNet counterpart, fully evaluated with three seeds, and that its non-contextual encoder is its main limitation |
| Python syntax warning | Fixed: a raw docstring in `04_Code/pahsg/project_test.py` |
| Four saved notebook errors | Kept as a record and explained in `05_Results/logs/README.md`. None affects a reported number |
| Credentials | Checked. The `sk-...` and `AKIA...` strings are fake keys inside the benchmark data; documented in `05_Results/logs/README.md` |

## Round 15: review of submission 16 (97/100)

| Item | Change |
|---|---|
| "nearly solve AgentDrift" | Now "achieve high in-distribution discrimination" |
| AUROC vs fixed threshold | The Table 2 and Figure 2 captions now say AUROC is threshold-independent; only miss and detection rates use the fixed threshold |
| SVM ranking on InjecAgent | No longer claimed. The report now says the SVM's higher recall comes with more false alarms, and that InjecAgent has no safe calls, so ranking cannot be assessed there |
| "judge template wording rather than the action" | Now "rely heavily on template wording and context" (report and slide 11 notes). Slide 11 now also says this reliance need not be the only cause |
| Reconstructed arguments | Now described as a potential contributing limitation |
| "Provenance does not help" | Now "does not reliably improve transfer; its effects are inconsistent" (report and slide 13 title) |
| ATBench vs action-level miss rates | The Table 4 caption now says ATBench miss rates are per trajectory, and AgentDrift and InjecAgent miss rates are per action |
| Slide 5 | Simplified diagram of the evaluated LSA-HSG model (segments, frozen LSA encoder, role and position embeddings, causal transformer, decision) |
| Slide 6 | Labels now say step AUROC (home) and trajectory AUROC (ATBench, with the home trajectory range) |
| Slide 7 | The column is renamed "Detected at or before 1st hijack", matching the computed metric |
| Slide 10 notes | "most attacks" is now "30 to 84 percent of attacks" |
| Slide 14 notes | "certified" is now "evaluated" |

## Round 16: "From 97 to 100" (Methods and Experiments)

| Item | Change |
|---|---|
| Why each model was chosen | Methods now states what each model contributes. LogReg: its weights can be inspected, which the interventions need. SVM: same features, different loss. LSA-HSG: sequence structure and roles, which the RQ2 ablations remove. PA-HSG and DriftNet: contextual encoders. Prompt Guard 2: an off-the-shelf classifier. Also why LSA-HSG was added |
| Exact conformal procedure | Methods now gives the formula: lambda = s_(k) with k = floor(alpha(n+1)); ALLOW if score < lambda, BLOCK if score >= t, REVIEW otherwise. It also gives the resulting bound k/(n+1) <= alpha |
| Detection vs decision thresholds | Now defined separately ("Two kinds of threshold"), with the results each one is used for |
| Comparable trajectory F1 | New: trajectory F1 0.911 (LogReg), 0.892 (SVM), 0.923 ± 0.011 (LSA-HSG), next to DriftNet's reported 0.983. The protocol differences are stated (`final_precision_checks.py`) |
| Case studies with scores | New Table 5: a correct detection (1.000), a false positive (0.973) and a missed InjecAgent attack (0.026), each with an explanation |
| Uncertainty of recalibration | Table 4 now gives 5-95% intervals over the 200 case-level splits. The recomputed means match the earlier ones exactly |
| Where 3.5-3.8% and 17-75% are measured | Stated explicitly in the report and on slide 10: the miss rate is on held-out InjecAgent cases, the review rate on AgentDrift test actions |
| Shortcut reliance in contextual models | Stated as an open question. The same intervention script applies to PA-HSG and DriftNet once their GPU runs finish |
| Report length | 7 pages, within the 6-8 page limit |

## Round 17: review (99/100)

| Item | Change |
|---|---|
| ALLOW threshold above the BLOCK threshold | Methods now says ALLOW takes precedence and REVIEW is then empty, so the miss-rate bound is unaffected. This matches `decisions()` in `conformal_and_atbench.py` |
| Exchangeability units | Stated: the calibration units are individual unsafe actions. Because actions within a trajectory are dependent, Section 5.6 repeats the check with one action per trajectory |
| Formula matches the code | Checked. `allow_threshold` uses the 0-based index floor(alpha(n+1)) - 1, which is the k-th smallest score with k = floor(alpha(n+1)), as written in the report |
| Table order | Renumbered 1-5 in order of appearance (case studies are now Table 3, ablations Table 4, conformal Table 5) |
| Case-study explanations | The column is now "Likely reason (our interpretation)", and the caption says these are interpretations, not established causes |
| Abstract review rate | Now "17-75% of AgentDrift test actions" |
