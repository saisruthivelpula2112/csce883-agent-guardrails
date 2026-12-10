# Reproducibility and execution

All data is in `08_Data/` (checksums in `08_Data/SHA256SUMS.txt`). Dependencies: `requirements.txt` (Python 3.10+).

## One command for every CPU result

    pip install -r requirements.txt
    bash 04_Code/src/run_all_cpu.sh             # everything, about 2 hours (LSA-HSG runs dominate)
    QUICK=1 bash 04_Code/src/run_all_cpu.sh     # TF-IDF models, LSA-HSG seed 42 and all analyses, about 20 minutes

It writes `results/` with one folder per model run and the analysis JSON files, then the figures. `python 04_Code/src/build_paper.py + build_supplementary.py` (run inside `results/`) rebuilds the report PDF.
Clean-environment check: `QUICK=1` was run in an empty folder containing only this submission's `04_Code/src` and `08_Data` (checksums verified). Both TF-IDF models (both context windows) and every analysis reproduced exactly (all metrics within 1e-6). LSA-HSG seed 42 reproduced within seed variability (ATBench AUROC 0.634 vs 0.648 reported; 3-seed SD 0.027), because neural training on CPU is not bitwise deterministic across machines and thread counts. Details: `05_Results/analysis/clean_reproduction_check.json`.

## GPU results (Colab T4)

Open `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` and run it top to bottom. It uses the same `04_Code/src` scripts and `08_Data`:

| Experiment | Command (inside the notebook) | Output folder |
|---|---|---|
| DriftNet reproduction, frozen MPNet, seeds 42/1/2 | `colab_baselines.py driftnet --encoder mpnet --seed S --epochs 5` | `driftnet_mpnet_seedS/` |
| Prompt Guard 2 zero-shot | `colab_baselines.py promptguard` | `promptguard2/` |
| PA-HSG full data: training (complete, 46,410 steps) and evaluation (pending) | `pahsg_train_gpu.py` (training); evaluation: `04_Code/notebooks/CSCE883_Evaluate_PAHSG.ipynb` (`pahsg_cross_benchmark_eval.py --model-dir ...`) | `pahsg_v2_full/` |
| PA-HSG with trajectory head, 3 seeds, provenance and argument ablations | `pahsg_train_gpu.py --train-examples 8000 --seed S [--no-provenance / --flatten-args]` | `pahsg_{full,noprov,flatargs}_seedS/` |

Copy the result folders into `results/` and rerun steps 3-4 of `run_all_cpu.sh` (or `all_models_analysis.py`, `make_figures.py`, `build_paper.py + build_supplementary.py`): the new models enter every table and figure automatically.

## Configurations and seeds

| Model | Configuration | Seeds |
|---|---|---|
| TF-IDF + LogReg / Linear SVM | word 1-2-grams, 30,000 features, min_df 2, sublinear tf; class-balanced; LogReg max_iter 1000 | deterministic (random_state 42) |
| LSA-HSG | TF-IDF -> 256-d LSA (random_state 0) fitted on training segments; role + position embeddings; 3-layer causal transformer (d 128); 5 epochs; class-weighted BCE; epoch chosen on validation AUPRC | 42, 1, 2 |
| DriftNet reproduction | frozen all-mpnet-base-v2 segment encoder; same trunk; 5 epochs | 42, 1, 2 |
| PA-HSG | DeBERTa-v3-base, LoRA r 4 / alpha 8 / dropout 0.05 on query and value projections; typed provenance tokens + role embeddings; hidden 128; 1-layer causal transformer; action + trajectory heads; AdamW lr 2e-4, warm-up 6%, linear decay; batch 8; fp16; max 8 segments x 128 tokens | 42, 1, 2 |
| Bootstrap / recalibration | 1,000 resamples (seed 42; trajectory-clustered on AgentDrift); 200 case-level InjecAgent splits (seed 7) | fixed |

## Protocol guarantees
- Every trained model reads the same decision-time input (zero-shot Prompt Guard 2 scores only the last observation plus the candidate call, truncated to 512 tokens): user task, up to 6 previous observations and the candidate call; never the call's own response, later steps or AgentDrift `world` metadata.
- One threshold per model at 5% FPR on AgentDrift validation; the test split is scored once.
- Every number in the report is read by `build_paper.py + build_supplementary.py` from the result files above; see `METRICS_AND_PROPOSAL_COMPLIANCE.md` for each definition.
