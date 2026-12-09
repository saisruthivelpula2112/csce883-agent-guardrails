# Experiment logs

- `experiment_run_log.md`: every analysis cell that was run for the final results (CPU), in time order, with its duration and the files it wrote. Failed cells are listed too.
- `experiment_cells_with_outputs.ipynb`: those same cells, including their printed output.
- `environment.lock.json`: exact package versions of the Python environment used for these runs.
- Per-run metrics and per-example scores are in `../runs/<model>/final_report.json` and the `*_scores.csv` files.
- Earlier development and Colab runs are in `../earlier_development/` and `../archive_superseded/`. The GPU runs that are still pending will write their logs under `../runs/` when `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` is run.

## Failed cells kept in the log (not deleted, on purpose)

`experiment_cells_with_outputs.ipynb` keeps four cells that ended in an error. Each was followed by a corrected cell, and none of them affects a reported number:

| Cell | Error | Cause and what followed |
|---|---|---|
| 11 | `NameError: allow_threshold` | A check of the review-rate claim referred to a variable from another cell. It was rerun with the threshold recomputed (next cell). |
| 15 | `PdfiumError` | The report was rendered for inspection while its PDF was still being rewritten. The PDF was then rebuilt and checked successfully. |
| 20 | `KernelDied` | The compute service restarted during an in-notebook LSA-HSG training run, after epoch 5 had been logged. The LSA-HSG runs were then trained as separate jobs, whose outputs are in `../runs/lsa_hsg_*`. |
| 95 | `KeyError` | A smoke test of the PA-HSG evaluation code (20 examples, randomly initialised encoder) failed while loading the checkpoint. It was rerun successfully in cell 97. It is a code test only; no reported number comes from it. |

## Strings that look like credentials

Text such as `sk-...` or `AKIA...` occurs inside the benchmark data (`08_Data/`, `05_Results/earlier_development/`). These are fake keys that are part of the synthetic agent trajectories, not real credentials. No real tokens or passwords are in this repository.

## PA-HSG full-data training on Colab

`colab_pahsg_full_training.ipynb` is the student's Colab notebook (Tesla T4) for the full-data PA-HSG run, kept with its outputs. The final cell shows training reaching step 46,410 of 46,410 with a best AgentDrift validation AUROC of 0.995 (n = 8,775 validation actions, 1,647 hijacked). Earlier cells include failed attempts, such as a `FileNotFoundError` after a Colab session reset, followed by restoring the files and resuming. The model was saved to Google Drive (`pahsg_colab_v2_full_seed42`). Its test and cross-benchmark evaluation uses `04_Code/notebooks/CSCE883_Evaluate_PAHSG.ipynb`.
