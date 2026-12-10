# Saved models

| Path | What it is |
|---|---|
| `baselines/tfidf_logreg_hist6.joblib`, `baselines/svm_hist6.joblib` | Primary TF-IDF pipelines (shared 6-observation inputs), scikit-learn; `joblib.load(...).predict_proba(texts)` |
| `baselines/tfidf_logreg.joblib`, `baselines/linear_svm.joblib` | 3-observation versions (sensitivity) |
| `lsa_hsg_seed{42,1,2}/lsa_hsg_heads.pt` | LSA-HSG transformer weights per seed. The LSA encoder is refitted deterministically (random_state 0) from the training split by `colab_baselines.py --encoder lsa` |
| `lsa_hsg_trajhead/seed{42,1,2}.pt` | LSA-HSG with the trajectory-risk head |
| `pahsg_config.json` | PA-HSG configuration (pilot and full-data run) |
| `pahsg_step85_integration_test/` | LoRA adapter, heads and tokenizer from a 16-example integration test: shows the weight format only, not used for any result |

**PA-HSG trained weights:** full-data training is complete (46,410 / 46,410 steps). The weights are on Google Drive at `MyDrive/CSCE883_Colab/pahsg_colab_v2_full_seed42/` and are available on request; their test evaluation is pending (`04_Code/notebooks/CSCE883_Evaluate_PAHSG.ipynb`).
`04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` finishes it and packs the final LoRA adapter, heads and tokenizer, plus the 3-seed PA-HSG runs, into `gpu_results.zip`; they are added here when available.
The 200-example CPU pilot checkpoint was not uploaded from the local machine; its metrics are in `05_Results/runs/pahsg_cpu_pilot/`.
