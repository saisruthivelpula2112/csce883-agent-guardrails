# Results

Every number in the report and slides is read from these files.

- `runs/<run>/` one folder per trained model run, named exactly as in the code:
  `val_scores.csv` (validation scores, used only to fix the threshold), `test_step_scores.csv` (every AgentDrift test tool action),
  `atbench_record_scores.csv` (ATBench record scores, max over actions), `injecagent_scores.csv` (InjecAgent attacker calls),
  `final_report.json` (all per-model metrics, from `score_report.py`); trajectory-head runs also have `traj_head_*.csv`.
  - `tfidf_logreg_hist6`, `svm_hist6`: primary TF-IDF baselines (shared 6-observation inputs)
  - `tfidf_logreg`, `svm`: 3-observation versions (context-window sensitivity). **Not the reported results**: the report uses the `*_hist6` runs, so numbers here differ (for example LogReg misses 93.0% of InjecAgent attacks with 3 observations versus 87.9% reported)
  - `lsa_hsg_seed{42,1,2}`, `lsa_hsg_noroles*`, `lsa_hsg_flatargs*`, `lsa_hsg_trajhead_seed*`: LSA-HSG, ablations, trajectory head
  - `pahsg_cpu_pilot`: PA-HSG 200-example CPU pilot metrics
- `analysis/all_models_analysis.json`: every model and seed together (summaries, calibration, prevention, delays, risk sources, attack types, recalibration, McNemar, ablations, trajectory head)
- `analysis/tfidf_extras.json`: shortcut analysis, tag ablation, error and delayed-trigger cases
- `analysis/extra_analyses.json`: domains, seen/unseen tools, counterfactual tests, learning curves, threshold sensitivity, argument sensitivity, paired ablation CIs, correct detections, cost
- `analysis/compliance_fixes.json`, `analysis/trajectory_head_summary*.json`: earlier compliance checks (superseded by the files above, kept for the record)
- `archive_superseded/`: earlier result layouts and 3-observation analyses; `earlier_development/`: development-stage outputs. Not used by the report.

GPU runs (DriftNet, Prompt Guard 2, PA-HSG) will appear as `runs/driftnet_mpnet_seed*`, `runs/promptguard2`, `runs/pahsg_*` when completed.
