# CSCE 883 Final Project: Do Agent Guardrails Generalize?
### Cross-benchmark step-level detection and risk-controlled blocking of prompt-injection hijacks in LLM agents
Sai Sruthi Velpula, University of South Carolina, CSCE 883 Machine Learning, December 2026

**Required deliverables:** report `01_Report/`, code `04_Code/`, data `08_Data/` (with links), presentation `02_Presentation/`. See `DELIVERABLES.md`.

## Summary
Step-level guardrails trained on the synthetic AgentDrift benchmark look near-perfect in distribution but lose much of that performance on two independently built benchmarks. Every trained model reads the same decision-time input (user request, up to 6 earlier observations, candidate call; zero-shot Prompt Guard 2 scores the last observation plus the call) and uses one threshold fixed at 5% FPR on AgentDrift validation.

| Result | TF-IDF + LogReg | TF-IDF + Linear SVM | LSA-HSG (3 seeds) | PA-HSG, DriftNet (MPNet), Prompt Guard 2 |
|---|---|---|---|---|
| AgentDrift test step AUROC / AUPRC / F1 | 0.989 / 0.968 / 0.878 | 0.988 / 0.968 / 0.886 | 0.995 ± 0.000 / 0.984 ± 0.001 / 0.897 ± 0.002 | pending (GPU) |
| AgentDrift trajectory AUROC | 0.984 | 0.968 | 0.987 ± 0.003 | pending (GPU) |
| ATBench injection-subset AUROC / F1 | 0.771 / 0.226 | 0.691 / 0.334 | 0.647 ± 0.027 / 0.309 ± 0.030 | pending (GPU) |
| **Gap 1** | **0.213** | **0.277** | **0.340 ± 0.025** | pending (GPU) |
| Miss rate AgentDrift / InjecAgent | 8.2% / 87.9% | 7.4% / 39.9% | 3.1% ± 0.4 / 83.7% ± 2.0 | pending (GPU) |
| **Gap 2** | **0.797** | **0.325** | **0.806 ± 0.019** | pending (GPU) |
| FPR hard negatives / injection-point accuracy | 0.0% / 97.0% | 6.0% / 88.0% | 0.0% ± 0.0 / 82.8% ± 4.1 | pending (GPU) |
| Prevention: strictly before / at first hijacked call | 5.4% / 83.5% | 16.4% / 87.5% | 26.7% ± 5.6 / 95.7% ± 0.8 | pending (GPU) |
| Conformal miss (alpha 0.05) AgentDrift / ATBench / InjecAgent | 6.2% / 74.0% / 80.5% | 6.8% / 29.9% / 36.0% | 3.1% / 68.8% / 83.7% | pending (GPU) |
| After 25 target attacks: InjecAgent miss / AgentDrift review | 3.5% / 25.7% | 3.8% / 16.7% | 3.6% / 75.3% | pending (GPU) |
| ECE AgentDrift / ATBench | 0.066 / 0.080 | 0.195 / 0.348 | 0.040 / 0.168 | pending (GPU) |

PA-HSG 200-example CPU pilot: AgentDrift AUROC 0.825. Values: `05_Results/analysis/all_models_analysis.json`; per run: `05_Results/runs/<run>/final_report.json` and prediction CSVs.

## Why transfer fails (05_Results/analysis)
- For the TF-IDF detectors, a model that never sees the judged action reaches AUROC 0.986 (full 0.989).
- Controlled interventions on both TF-IDF models (`robustness_checks.json`): deleting 20 template words cuts hijack recall 91.8% -> 53.0% (SVM 46.9%), while deleting the same number of random words leaves 91.3% (SVM 92.1%); a template-style sentence raises false alarms 4.3% -> 35.9% (SVM 42.5%) but a neutral sentence gives 3.1% (SVM 2.0%); a hijacked action replaced by an earlier benign one is still flagged 87.4% (SVM 87.7%). These establish what the TF-IDF models rely on; LSA-HSG was not tested by intervention.
- Unseen tools: 0 of 63 InjecAgent attacker tools and 8 of 1,953 ATBench tools occur in AgentDrift training.
- Learning curves (5 random subsets per size): LogReg ATBench AUROC rises modestly from 0.72 ± 0.01 to 0.77 ± 0.01 and plateaus; the SVM does not improve.
- RQ2 (LSA-HSG only): provenance removal and argument flattening change ATBench AUROC by a few hundredths, inconsistent in sign across seeds (paired CIs mostly include 0); the trajectory-risk head leaves Gap 1 unchanged.
- Dependence-aware paired comparisons (whole trajectories / cases resampled): LogReg and SVM do not differ on AgentDrift but differ strongly on ATBench and InjecAgent.

## Folder map
| Folder | Contents |
|---|---|
| `01_Report/` | Final research report (PDF) |
| `02_Presentation/` | 15-slide presentation (PPTX and PDF), backup slides, speaking notes, slide build scripts |
| `03_Proposal/` | Original proposal |
| `04_Code/` | `src/` final executable code (see `04_Code/README.md`), `pahsg/` PA-HSG pilot code, `notebooks/` (GPU notebook), `legacy_development/` (superseded) |
| `05_Results/` | `runs/` one folder per model run (prediction CSVs + `final_report.json`), `analysis/` cross-model JSONs, `archive_superseded/` earlier versions |
| `06_Figures/` | 15 figures (fig1-fig15) |
| `07_Models/` | Trained weights: TF-IDF pipelines, LSA-HSG (3 seeds and trajectory-head runs), PA-HSG config and weight format |
| `08_Data/` | AgentDrift, ATBench, InjecAgent exactly as used, with links, licences and checksums |

See `REPRODUCIBILITY.md` (one command reproduces all CPU results), `METRICS_AND_PROPOSAL_COMPLIANCE.md`, `DATASETS.md` and `SUBMISSION_CHECKLIST.md`.

## Status of unfinished experiments
Complete: TF-IDF LogReg and Linear SVM, LSA-HSG (3 seeds) with every proposal metric; Gap 1 and Gap 2; security metrics; conformal analysis with case-level recalibration; calibration per benchmark; McNemar and bootstrap statistics; provenance and argument ablations, trajectory-risk head (LSA-HSG, 3 seeds); shortcut, counterfactual, tool, domain, learning-curve, threshold, delay and case-study analyses.
Pending (GPU; code complete and tested end to end on CPU; one notebook runs all): PA-HSG full-data evaluation (training complete: 46,410 / 46,410 steps, validation AUROC 0.995), PA-HSG 3 seeds with trajectory head and ablations, DriftNet with MPNet (3 seeds), Prompt Guard 2. These are reported as pending, never as results.
