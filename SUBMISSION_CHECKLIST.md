# Submission checklist (43 items)

Also see `99_Process_Notes/REVIEW_RESPONSE.md` (review responses) and `METRICS_AND_PROPOSAL_COMPLIANCE.md`.

| # | Item | Location | Status |
|---|---|---|---|
| 1 | Final Research Report (PDF) | `01_Report/CSCE883_Final_Report.pdf` (7 pages, workshop format, course section order) + `CSCE883_Supplementary_Material.pdf` (22 pages) | Complete; GPU experiments marked pending |
| 2 | Final PowerPoint Presentation (PPTX) | `02_Presentation/CSCE883_Final_Presentation.pptx` (15 slides; 10 on results and analysis) | Complete |
| 3 | PDF Version of Presentation | `02_Presentation/CSCE883_Final_Presentation.pdf` | Complete |
| 4 | Presentation Speaking Notes | `02_Presentation/CSCE883_Presentation_Speaking_Notes.pdf` (also in PPTX notes) | Complete |
| 5 | Original Final Project Proposal (PDF) | `03_Proposal/Final_Project_Proposal.pdf` | Complete |
| 6 | Complete Python Source Code | `04_Code/src/` (index: `04_Code/README.md`) | Complete. The Colab variant `project_train_colab_v2.py` was not kept; `04_Code/src/pahsg_train_gpu.py` implements the extended architecture (provenance tokens, trajectory head), which differs from the simpler model trained on Colab, and the Colab training notebook with its log is in `05_Results/logs/` |
| 7 | Google Colab Training Notebook (.ipynb) | `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb`, `CSCE883_Colab_PAHSG_Training.ipynb` | Complete |
| 8 | TF-IDF Logistic Regression Code | `04_Code/src/compliance_checks.py` (shared inputs), `tfidf_final_eval.py` (3-observation) | Complete |
| 9 | Linear SVM Code | `04_Code/src/compliance_checks.py`, `linear_svm_eval.py` | Complete |
| 10 | PA-HSG Training and Evaluation Code | `04_Code/src/pahsg_train_gpu.py`, `pahsg_cross_benchmark_eval.py`, `04_Code/pahsg/` | Complete; tested end to end on CPU; GPU run pending |
| 11 | DriftNet Reproduction Code | `04_Code/src/colab_baselines.py driftnet --encoder mpnet` | Code complete; GPU run pending (CPU LSA variant complete) |
| 12 | Prompt Guard 2 Evaluation Code | `04_Code/src/colab_baselines.py promptguard` | Code complete; GPU run pending |
| 13 | AgentDrift Dataset Preprocessing Code | `04_Code/src/colab_baselines.py` (`agentdrift_examples`) | Complete |
| 14 | ATBench Dataset Preprocessing Code | `04_Code/src/colab_baselines.py` (`atbench_examples`) | Complete |
| 15 | InjecAgent Dataset Preprocessing Code | `04_Code/src/injecagent_eval.py`, `colab_baselines.py` (`injecagent_examples`) | Complete |
| 16 | AgentDrift P1 Evaluation Results | `05_Results/runs/*/final_report.json` (`agentdrift_P1_step`) | Complete for trained models |
| 17 | ATBench Zero-Shot Transfer Results | `05_Results/runs/*/atbench_record_scores.csv`, `final_report.json` | Complete for trained models |
| 18 | InjecAgent Evaluation Results | `05_Results/runs/*/injecagent_scores.csv`, `final_report.json` | Complete for trained models |
| 19 | Gap 1 Generalization Analysis | `final_report.json` (`gap1`), `analysis/all_models_analysis.json` | Complete |
| 20 | Gap 2 Generalization Analysis | `final_report.json` (`gap2`), `analysis/all_models_analysis.json` | Complete |
| 21 | Baseline Model Comparison Results | `05_Results/analysis/all_models_analysis.json` (`groups`, `mcnemar`) | Complete |
| 22 | Hard-Negative Evaluation Results | `final_report.json` (`hard_negative_failed_injection`) | Complete |
| 23 | Injection-Point and Prevention-Rate Analysis | `analysis/all_models_analysis.json` (`injection_point_accuracy`, `prevention_strictly_before`, `prevention_at_or_before`) | Complete |
| 24 | Provenance Ablation Results | `analysis/all_models_analysis.json` (`ablations`), `analysis/extra_analyses.json` (paired CIs) | Complete for LSA-HSG (3 seeds); PA-HSG code ready |
| 25 | Argument-Structure Ablation Results | same as above | Complete for LSA-HSG (3 seeds); PA-HSG code ready |
| 26 | Conformal Risk-Control Results | `final_report.json` (`conformal`), `analysis/all_models_analysis.json` (`recal_*`) | Complete |
| 27 | Statistical Analysis and Confidence Intervals | `final_report.json` (bootstrap CIs), `analysis/all_models_analysis.json` (`mcnemar`, seeds) | Complete |
| 28 | Model Performance Comparison Graphs | `06_Figures/fig1, fig12-fig15` | Complete |
| 29 | PA-HSG Architecture Diagram | `06_Figures/fig6_pahsg_architecture.png` | Complete |
| 30 | Generalization-Gap Figures | `06_Figures/fig7_gap1_atbench.png`, `fig3_gap2_miss_rates.png` | Complete |
| 31 | Confusion Matrices | `06_Figures/fig2_confusion_matrices.png` | Complete |
| 32 | Risk-Coverage Curves | `06_Figures/fig4_risk_coverage.png` (all three benchmarks), `fig5_conformal_recalibration.png` | Complete |
| 33 | Final PA-HSG Model Checkpoint | Google Drive `MyDrive/CSCE883_Colab/pahsg_colab_v2_full_seed42/` | Training complete (46,410 / 46,410 steps; log in `05_Results/logs/colab_pahsg_full_training.ipynb`). Weights on Drive, available on request |
| 34 | LoRA Adapter and Hierarchical Model Weights | `07_Models/` (LSA-HSG heads, 3 seeds + trajectory head); PA-HSG weights from the GPU notebook | LSA-HSG complete; PA-HSG pending |
| 35 | Saved Baseline Models | `07_Models/baselines/` | Complete |
| 36 | Model Configuration Files | `07_Models/baselines/config.json`, `07_Models/pahsg_config.json`, `REPRODUCIBILITY.md` (all configurations and seeds) | Complete |
| 37 | Experimental Metrics (JSON) | `05_Results/runs/*/final_report.json`, `05_Results/analysis/*.json` | Complete |
| 38 | Prediction Results (CSV) | `05_Results/runs/*/*.csv` | Complete |
| 39 | README_FINAL.md | `README_FINAL.md` | Complete |
| 40 | requirements.txt | `requirements.txt` | Complete |
| 41 | Dataset Sources and Access Instructions | `08_Data/` (all data, links, licences, checksums), `DATASETS.md` | Complete; AgentDrift verified byte-identical to the official release |
| 42 | Reproducibility and Execution Instructions | `REPRODUCIBILITY.md`, `04_Code/src/run_all_cpu.sh` | Complete; verified from a clean folder |
| 43 | Final Submission ZIP File | `CSCE883_Final_Project_Submission.zip` | Complete |


## Official course requirements (added for the final submission)

| Requirement | Status |
|---|---|
| Report 6-8 pages, sections Abstract / Introduction / Related Work / Data / Methods / Experiments / Conclusion | Done: 7 pages |
| Supplementary material in a separate file | Done: `CSCE883_Supplementary_Material.pdf` |
| Declaration of contributions | Done (report section and supplementary cover) |
| Public GitHub/GitLab link in the report | In the report: https://github.com/saisruthivelpula2112/csce883-agent-guardrails (the student must push this folder there; `PUSH_TO_GITHUB.md`) |
| Presentation 12-15 slides, 10 minutes, required sections | Done: 15 slides, notes about 1,200 words (about 9 minutes) |
| PDF of the slides | Done: `02_Presentation/CSCE883_Final_Presentation.pdf` |
| One ZIP of everything | Done |

## Status on 9 December, evening

| Item | Status |
|---|---|
| Report | Final: 7 pages, tables 1-5 in order |
| Supplementary, slides, speaking notes | Final; numbers checked against the report |
| Logs and environment | `05_Results/logs/` |
| Checkpoints included | TF-IDF LogReg and SVM (`07_Models/baselines/`), LSA-HSG seeds 42/1/2 and trajectory head, PA-HSG integration-test checkpoint |
| `project_train_colab_v2.py` | **Missing**: on the student's Google Drive. The included `04_Code/src/pahsg_train_gpu.py` implements the extended architecture (provenance tokens, trajectory head), which differs from the simpler model trained on Colab |
| Final PA-HSG model (training complete) | On the student's Google Drive, available on request. Evaluation: `04_Code/notebooks/CSCE883_Evaluate_PAHSG.ipynb` |
| PA-HSG test/cross-benchmark evaluation, DriftNet (MPNet), Prompt Guard 2 | **Pending (GPU)**: code included; reported as pending everywhere |
| GitHub | **Published**: https://github.com/saisruthivelpula2112/csce883-agent-guardrails (public; same report, slides, code, results and logs as this ZIP; raw ATBench file and `05_Results/earlier_development/` excluded because of fake key strings; both are in this ZIP) |
