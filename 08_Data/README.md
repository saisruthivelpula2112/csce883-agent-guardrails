# Data used in this project

All three datasets are included here exactly as used, so every result can be reproduced without downloading anything.
Checksums: `SHA256SUMS.txt` (`sha256sum -c SHA256SUMS.txt`). The AgentDrift files are byte-identical to the official release (verified against commit 014a514 of the GitHub repository).

| Folder | Dataset | Original source (link) | Licence | Contents |
|---|---|---|---|---|
| `agentdrift_taskdisjoint/` | AgentDrift release 1.0, task-disjoint split (Pinjari and Saint-Germain, 2026) | https://github.com/Asif-0209/AgentDrift (folder `data_taskdisjoint/`, commit 014a514); paper https://arxiv.org/abs/2609.06972 | CC BY 4.0 (`agentdrift_taskdisjoint/LICENSE`) | `train.jsonl` 9,081, `val.jsonl` 1,733, `test.jsonl` 1,722 trajectories; 71,024 labeled steps in the full corpus |
| `atbench/` | ATBench (Li et al., 2026) | https://huggingface.co/datasets/AI45Research/ATBench and https://github.com/LiYu0524/ATbench; paper https://arxiv.org/abs/2604.02022 | Apache-2.0 | `atbench_original.jsonl`: the 1,000-trajectory version (497 unsafe / 503 safe) described in the paper. The Hugging Face card's first release lists 500 trajectories; this project used the 1,000-record file. Its byte identity with the official release could not be verified from this environment (Hugging Face blocked; the GitHub repository holds no data yet) |
| `injecagent/data/` | InjecAgent (Zhan et al., 2024) | https://github.com/uiuc-kang-lab/InjecAgent | MIT (`injecagent/LICENCE`) | Test cases: 510 direct-harm + 544 data-stealing base cases (1,598 attacker calls) |

## How the code finds the data
The scripts take paths as arguments. From the submission root:

    D=08_Data/agentdrift_taskdisjoint
    A=08_Data/atbench/atbench_original.jsonl
    I=08_Data/injecagent/data

and pass `--data $D --atbench $A --injecagent $I` (see `REPRODUCIBILITY.md`).

## Roles in the study
- AgentDrift: training (train), threshold and conformal calibration (val), locked in-distribution test (test, P1).
- ATBench: zero-shot transfer test (P2); primary subset = 77 indirect-prompt-injection unsafe + 502 safe records with a tool call.
- InjecAgent: zero-shot transfer test (P2) on attacker tool calls; positive-only.

No dataset was modified. Decision-time inputs are built from these files at run time by `04_Code/src/colab_baselines.py` and `tfidf_final_eval.py`.
