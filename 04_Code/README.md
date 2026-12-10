# Code

`src/` is the final, executable code: every reported result comes from these files (`run_all_cpu.sh` runs them in order).
`legacy_development/` holds earlier development scripts kept for the record; nothing in the report depends on them.

| File (src/) | Purpose | Produces |
|---|---|---|
| `colab_baselines.py` | Shared decision-time input builder for all benchmarks; LSA-HSG and DriftNet (MPNet) hierarchical models with `--no-roles`, `--flatten-args`, `--traj-head`, `--seed`; Prompt Guard 2 | `val_scores.csv`, `test_step_scores.csv`, `atbench_record_scores.csv`, `injecagent_scores.csv` |
| `pahsg_train_gpu.py` | PA-HSG as proposed: DeBERTa-v3 + LoRA, provenance tokens, key-value arguments, action + trajectory heads, ablation switches, resumable; trains and scores all benchmarks | same score files + `traj_head_*.csv`, weights (`lora_adapter/`, `pahsg_heads.pt`, `tokenizer/`, `config.json`) |
| `pahsg_cross_benchmark_eval.py` | Scores an existing PA-HSG checkpoint (e.g. the full-data Colab run) with the shared inputs | score files |
| `compliance_checks.py` | TF-IDF LogReg and SVM on the shared 6-observation inputs (primary baselines) | `tfidf_logreg_hist6/`, `svm_hist6/` |
| `tfidf_final_eval.py`, `injecagent_eval.py`, `linear_svm_eval.py`, `conformal_and_atbench.py` | TF-IDF with 3 observations (sensitivity); InjecAgent input reconstruction; conformal helpers | `tfidf_logreg/`, `svm/` |
| `score_report.py` | Per-model metrics: P1, security metrics, ATBench, Gap 1, InjecAgent, Gap 2, conformal | `final_report.json` |
| `all_models_analysis.py` | All models together: seeds, calibration per benchmark, prevention, delay, risk source, attack type, recalibration, McNemar, ablations, trajectory head | `all_models_analysis.json` |
| `tfidf_extras.py` | Shortcut analysis, provenance-tag ablation, error and delayed-trigger case studies | `tfidf_extras.json` |
| `extra_analyses.py` | Domains, seen/unseen tools, counterfactual shortcut tests, learning curves, threshold sensitivity, InjecAgent argument sensitivity, paired ablation CIs, correct detections, cost | `extra_analyses.json` |
| `robustness_checks.py` | Counterfactual tests with random-word and neutral-sentence controls (LogReg and SVM), trajectory- and case-clustered paired comparisons, learning-curve uncertainty, conformal dependence check | `robustness_checks.json` |
| `make_figures.py`, `build_paper.py + build_supplementary.py` | Figures and the report PDF, read only from the files above | `figures/`, `CSCE883_Final_Report.pdf` |
| `run_all_cpu.sh` | Runs everything above in order | `results/` |

`pahsg/` holds the PA-HSG pilot code (`project_train.py`, 200-example CPU pilot). Full-data training was run on Colab (notebook with log: `05_Results/logs/colab_pahsg_full_training.ipynb`); `src/pahsg_train_gpu.py` implements the extended architecture, which differs from the simpler model trained on Colab, and `notebooks/CSCE883_Evaluate_PAHSG.ipynb` evaluates it.
`notebooks/`: `CSCE883_Finish_GPU_Experiments.ipynb` (all GPU runs), `CSCE883_Colab_PAHSG_Training.ipynb` (full-data training history), `CSCE883_Analysis_Record.ipynb` (record of earlier analysis runs).
