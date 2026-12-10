# Finishing the GPU experiments on Colab (DriftNet, Prompt Guard 2, PA-HSG)

These are the only parts of the proposal that need a GPU.

**Easiest route:** open `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` in Colab (T4 GPU) and run it top to bottom. It uses the data in `08_Data/`, runs DriftNet with MPNet (3 seeds) and Prompt Guard 2, and evaluates the trained PA-HSG model (training is already complete, 46,410 steps; for PA-HSG alone, `CSCE883_Evaluate_PAHSG.ipynb` is quicker) with `pahsg_cross_benchmark_eval.py`, and writes `gpu_results.zip` (scores, metrics, logs and final PA-HSG weights) to Drive.

The manual steps below do the same thing cell by cell.
Runtime: GPU (T4). Upload this ZIP's `04_Code/src/*.py` and your `data/` folder to `MyDrive/CSCE883_Colab/project/`.

## 1. Setup (about 2 minutes)
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/CSCE883_Colab/project
!git clone -q https://github.com/uiuc-kang-lab/InjecAgent.git 2>/dev/null || true
!pip install -q sentence-transformers
import torch; print('GPU:', torch.cuda.is_available())
```

## 2. DriftNet reproduction with its MPNet encoder (about 10 minutes per run)
```python
D='data/agentdrift/repository/data_taskdisjoint'; A='data/atbench_original.jsonl'
for s in (42, 1, 2):
    !python colab_baselines.py driftnet --data $D --atbench $A --injecagent InjecAgent/data --seed {s} --out results/driftnet_seed{s}
    !python score_report.py --scores results/driftnet_seed{s} --name driftnet_seed{s}
```

## 3. Prompt Guard 2 zero-shot (about 10 minutes)
Accept the licence at https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M, then:
```python
from huggingface_hub import notebook_login; notebook_login()
!python colab_baselines.py promptguard --data $D --atbench $A --injecagent InjecAgent/data --out results/promptguard2
!python score_report.py --scores results/promptguard2 --name prompt_guard_2
```
If access is not granted in time, add `--pg-model protectai/deberta-v3-base-prompt-injection-v2` and say so in the report.

## 4. PA-HSG (DeBERTa + LoRA)
Finish training with the resume cell of `CSCE883_Colab_PAHSG_Training.ipynb`.
Evaluate it with the same pipeline as every other model:

    python pahsg_cross_benchmark_eval.py --model-dir MyDrive/CSCE883_Colab/pahsg_colab_v2_full_seed42 --data $D --atbench $A --injecagent $I --out results/pahsg --max-steps 8 --max-tokens 128
    python score_report.py --scores results/pahsg --name pahsg

(`--checkpoint .../checkpoint_latest/training_state.pt` instead of `--model-dir` evaluates an unfinished run.) The script builds the same decision-time inputs as every other model (user task + 6 observations + candidate action) and writes the four standard score files. It was tested end to end on CPU with the saved step-85 LoRA adapter and heads.

## 5. After any of these
Send the `results/<model>/final_report.json` files back, and the report tables and slides can be updated with them.
