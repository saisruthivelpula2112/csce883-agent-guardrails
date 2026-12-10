# Do Agent Guardrails Generalize?

Repository: https://github.com/saisruthivelpula2112/csce883-agent-guardrails

**Cross-benchmark step-level detection and risk-controlled blocking of prompt-injection hijacks in LLM agents**
Sai Sruthi Velpula, CSCE 883 Machine Learning, University of South Carolina, December 2026.

We train prompt-injection detectors on AgentDrift and test them zero-shot on ATBench and InjecAgent. All detectors get identical decision-time inputs, and each has one fixed threshold.

| Model | AgentDrift step AUROC | ATBench traj. AUROC | Gap 1 | InjecAgent attacks missed |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.989 | 0.771 | 0.213 | 87.9% |
| TF-IDF + Linear SVM | 0.988 | 0.691 | 0.277 | 39.9% |
| LSA-HSG (3 seeds) | 0.995 | 0.647 | 0.340 | 83.7% |
| PA-HSG (DeBERTa), DriftNet (MPNet), Prompt Guard 2 | pending: GPU runs not finished | | | |

## Contents

| Folder | What it holds |
|---|---|
| `01_Report/` | `CSCE883_Final_Report.pdf` (7-page report) and `CSCE883_Supplementary_Material.pdf` (extended results) |
| `02_Presentation/` | 15-slide deck (`.pptx` and `.pdf`), backup slides, deck build scripts |
| `03_Proposal/` | Project proposal |
| `04_Code/` | `src/` holds every experiment, analysis, figure and report script. `pahsg/` holds the PA-HSG model. `notebooks/` holds the Colab notebooks, including a one-pass notebook for the pending GPU runs |
| `05_Results/` | Experiment logs (`logs/`), per-example score CSVs and metric JSONs (`runs/`, `analysis/`) |
| `06_Figures/` | All figures |
| `07_Models/` | Trained baseline and LSA-HSG weights |
| `08_Data/` | AgentDrift, ATBench and InjecAgent, with licences, source links and `SHA256SUMS.txt` |

## Reproduce

```bash
pip install -r requirements.txt
cd 04_Code/src && bash run_all_cpu.sh          # full CPU pipeline; QUICK=1 for a fast check
```

To run the GPU experiments, open `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` in Colab (see `COLAB_FINISH_GPU_EXPERIMENTS.md`). Details are in `REPRODUCIBILITY.md`; dataset provenance is in `DATASETS.md`.

## Declaration of contributions

This is an individual project. Sai Sruthi Velpula is the only group member and is responsible for all parts of the submitted work.

## Licences

The datasets keep their original licences: AgentDrift CC BY 4.0, ATBench Apache-2.0, InjecAgent MIT (see `08_Data/README.md`).

## Public repository exclusions
Two folders are in the submitted ZIP but not in the public GitHub repository: the raw ATBench file (`08_Data/atbench/atbench_original.jsonl`) and `05_Results/earlier_development/`. They contain strings shaped like access keys (for example `AKIA...` and `sk-...`). These are fake keys that are part of the synthetic benchmark trajectories, not real credentials, but GitHub's secret scanning flags them. ATBench is public under Apache-2.0: https://huggingface.co/datasets/AI45Research/ATBench. Its SHA-256 checksum is in `08_Data/SHA256SUMS.txt`, so a downloaded copy can be checked against the one used here.
