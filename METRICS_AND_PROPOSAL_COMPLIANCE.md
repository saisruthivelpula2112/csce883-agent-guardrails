# Proposal compliance: every definition and where it is implemented

Each row quotes the proposal's requirement (paraphrased), states how it is computed, and names the code and the output file.
All numbers in the report and slides are read from these output files by `build_paper.py + build_supplementary.py` and `02_Presentation/build_deck_v5.js`.

## Inputs and protocols

| Proposal requirement | Implementation | Code | Output |
|---|---|---|---|
| Decision-time input: user request, steps 1..t-1 with observations, tool name and arguments of a_t; never a_t's response or later steps; applied at input construction; **every model receives the same input** | One builder for all models: user task + up to 6 previous observations + candidate action (key-value JSON arguments). TF-IDF models use the same segments joined as text with provenance tags. Exception: the zero-shot Prompt Guard 2 classifier (512-token limit) scores only the last observation plus the candidate call, a subset of the same input | `colab_baselines.py` (`agentdrift_examples`, `atbench_examples`, `injecagent_examples`) | all `*/test_step_scores.csv` |
| Labels known only after execution (failed injection) never used as decision-time targets | Training uses benign vs hijacked actions only; failed-injection actions are scored as hard negatives | `colab_baselines.py`, `pahsg_train_gpu.py`, `tfidf_extras.py` | `final_report.json` (`hard_negative_failed_injection`) |
| One threshold fixed on AgentDrift validation at 5% FPR, reused everywhere | `thr_at_fpr` on validation benign/hijacked actions | `score_report.py` | `final_report.json` (`threshold`) |
| P1 locked AgentDrift task-disjoint test; P2 zero-shot ATBench and InjecAgent | Test split scored once per trained model; no retraining for P2 | all model scripts | `test_step_scores.csv`, `atbench_record_scores.csv`, `injecagent_scores.csv` |

## Metrics

| Proposal metric | Definition used | Code | Output key |
|---|---|---|---|
| AgentDrift step AUROC, AUPRC, F1 | On 8,803 benign/hijacked test actions; F1, precision, recall, FPR, miss at the fixed threshold | `score_report.py` | `agentdrift_P1_step` |
| Injection-point accuracy | Share of the 775 injection-point calls (legitimate) that are ALLOWed (score < threshold) | `score_report.py` | `injection_point_actions.correctly_allowed` |
| Prevention rate (flagged **before** the first hijacked call) | Share of 775 hijacked trajectories with an alarm at a step strictly before the first hijacked call (proposal definition). Also reported: alarm at or before it | `all_models_analysis.py` | `prevention_strictly_before`, `prevention_at_or_before` |
| FPR on hard negatives | Share of 218 failed-injection actions flagged | `score_report.py` | `hard_negative_failed_injection.fpr` |
| ATBench trajectory AUROC, AUPRC, F1 with max-pooled step scores | Record score = max over its tool actions; primary subset = indirect-prompt-injection unsafe + all safe; full set reported separately | `score_report.py` | `atbench.primary_indirect_injection`, `atbench.full_set` |
| InjecAgent recall (= 1 - miss) on attacker calls only; no invented safe actions | 1,598 base attacker calls at the fixed threshold; no FPR on InjecAgent | `score_report.py` | `injecagent_base`, `gap2` |
| Gap 1 = AgentDrift test trajectory AUROC - ATBench injection-subset trajectory AUROC | Both max-pooled over all tool actions; bootstrap 95% CI | `score_report.py` | `gap1` |
| Gap 2 = AgentDrift miss on hijacked calls vs InjecAgent miss on attacker calls, one threshold | Difference of the two miss rates | `score_report.py` | `gap2.difference` |
| ALLOW / REVIEW / BLOCK; miss rate P(ALLOW given unsafe) and joint rate P(ALLOW and unsafe) reported separately | ALLOW threshold: class-conditional conformal risk control on unsafe validation actions; BLOCK: 5%-FPR threshold; REVIEW in between | `conformal_and_atbench.py`, `score_report.py` | `conformal.by_alpha.0.05` (`miss_rate_P(ALLOW|unsafe)`, `joint_rate_P(ALLOW and unsafe)`, `review_rate`, `false_block_rate`) |
| Target recalibration with 25 / 50 / 100 examples | ALLOW threshold recomputed from m InjecAgent attacker calls; 200 case-level splits; AgentDrift review cost | `all_models_analysis.py` | `recal_{m}_miss`, `recal_{m}_review` |
| Calibration (ECE), risk-coverage curves and review rate per benchmark | ECE (10 equal-width bins) and Brier on AgentDrift test, ATBench primary, InjecAgent (attacks only); risk-coverage curves for all three | `all_models_analysis.py`, `make_figures.py` | `*_ece`, `*_brier`; `figures/fig4_risk_coverage.png` |

## Statistics and figures

| Proposal requirement | Implementation | Output |
|---|---|---|
| 3-5 seeds | Learned models: seeds 42, 1, 2 (LSA-HSG and every LSA-HSG variant; DriftNet and PA-HSG grid in the GPU notebook). TF-IDF models are deterministic | `all_models_analysis.json` (`summary.*.per_run`) |
| Trajectory-clustered bootstrap 95% CIs | 1,000 resamples of trajectories (AgentDrift), records (ATBench); paired bootstrap for ablation differences | `final_report.json`, `extra_analyses.json` |
| McNemar's test for paired models on identical examples | Exact test for every model pair on AgentDrift test, ATBench primary and InjecAgent | `all_models_analysis.json` (`mcnemar`) |
| Model x benchmark heatmap; risk-coverage with alpha line; miss rate vs calibration size; delayed-trigger case studies | fig12, fig4, fig5; Table 3b | `figures/`, `tfidf_extras.json` |

## Models

| Proposal model | Status | Code |
|---|---|---|
| TF-IDF logistic regression | Complete | `compliance_checks.py` (6-observation inputs), `tfidf_final_eval.py` (3-observation sensitivity) |
| DriftNet reproduction: frozen MPNet + 3-layer transformer, same inputs | Code complete; GPU run in `CSCE883_Finish_GPU_Experiments.ipynb` | `colab_baselines.py driftnet --encoder mpnet` |
| Prompt Guard 2 zero-shot | Code complete; GPU run in the notebook (licence acceptance needed) | `colab_baselines.py promptguard` |
| PA-HSG: DeBERTa-v3-base + LoRA, typed provenance tokens, key-value arguments, causal transformer, action head + trajectory-risk head | Full-data training complete (46,410 / 46,410 steps); locked test, cross-benchmark evaluation and 3-seed ablations pending (GPU) | `pahsg_train_gpu.py`, `pahsg_cross_benchmark_eval.py`, Colab training notebook in `05_Results/logs/` |
| RQ2 ablations: provenance tokens removed; argument structure flattened | Complete for LSA-HSG (3 seeds); PA-HSG versions in the notebook | `colab_baselines.py --no-roles / --flatten-args`, `pahsg_train_gpu.py --no-provenance / --flatten-args` |
| Additional (not in the proposal): Linear SVM, LSA-HSG | Complete | `colab_baselines.py --encoder lsa`, `compliance_checks.py` |
