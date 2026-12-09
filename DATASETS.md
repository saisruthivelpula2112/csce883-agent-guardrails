# Dataset sources and access

All three datasets are included in `08_Data/` (see `08_Data/README.md`, with SHA-256 checksums). Original sources:

| Dataset | Source | Licence | Expected path |
|---|---|---|---|
| AgentDrift (task-disjoint split used by DriftNet) | https://github.com/Asif-0209/AgentDrift, folder `data_taskdisjoint/` (Pinjari and Saint-Germain, 2026, arXiv:2609.06972) | CC BY 4.0 | `08_Data/agentdrift_taskdisjoint/{train,val,test}.jsonl` |
| ATBench | Li et al. (2026), arXiv:2604.02022; https://huggingface.co/datasets/AI45Research/ATBench, https://github.com/LiYu0524/ATbench | Apache-2.0 | `08_Data/atbench/atbench_original.jsonl` (1,000 records) |
| InjecAgent | https://github.com/uiuc-kang-lab/InjecAgent (Zhan et al., 2024) | MIT | `08_Data/injecagent/data/` |

Counts verified in this project: AgentDrift 9,081 / 1,733 / 1,722 trajectories, 71,024 steps, no identical task text shared across splits.
ATBench 1,000 records (497 unsafe / 503 safe). InjecAgent 510 direct-harm + 544 data-stealing base cases (1,598 attacker calls).
Models downloaded at run time from Hugging Face: `microsoft/deberta-v3-base`, `sentence-transformers/all-mpnet-base-v2`, `meta-llama/Llama-Prompt-Guard-2-86M` (gated: accept the licence and log in).
