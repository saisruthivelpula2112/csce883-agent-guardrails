#!/usr/bin/env bash
# Reproduces every CPU result in the report, in order. Run from the submission root:
#   bash 04_Code/src/run_all_cpu.sh            (everything: about 2 hours, LSA-HSG runs dominate)
#   QUICK=1 bash 04_Code/src/run_all_cpu.sh    (skip LSA-HSG seeds 1, 2 and the ablation / trajectory-head runs: about 20 minutes)
# Results go to ./results/. GPU results (DriftNet with MPNet, Prompt Guard 2, PA-HSG) come from
# 04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb; copy their folders into ./results/ before step 4.
set -euo pipefail
ROOT=$(pwd); SRC=$ROOT/04_Code/src
D=$ROOT/08_Data/agentdrift_taskdisjoint; A=$ROOT/08_Data/atbench/atbench_original.jsonl; I=$ROOT/08_Data/injecagent/data
mkdir -p results; cd results
export PYTHONHASHSEED=0 PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"; unset PYTHONSAFEPATH
py() { python "$SRC/$1" "${@:2}"; }

echo "== 1. TF-IDF baselines with the shared 6-observation inputs (primary), plus prevention / recalibration checks"
py compliance_checks.py --baselines-only --data "$D" --atbench "$A" --injecagent "$I"   # -> tfidf_logreg_hist6/, svm_hist6/ (+ model.joblib)

echo "== 1b. TF-IDF baselines with 3 observations (context-window sensitivity)"
py tfidf_final_eval.py --data "$D" --out tfidf_logreg
py injecagent_eval.py --injecagent "$I" --model tfidf_logreg/model_with_provenance.joblib --agentdrift-metrics tfidf_logreg/metrics.json --out tfidf_logreg
py linear_svm_eval.py --data "$D" --lr-scores tfidf_logreg --injecagent "$I" --out svm
py conformal_and_atbench.py atbench --atbench "$A" --model tfidf_logreg/model_with_provenance.joblib --out tfidf_logreg
py conformal_and_atbench.py atbench --atbench "$A" --model svm/linear_svm.joblib --out svm
py score_report.py --scores tfidf_logreg --name tfidf_logreg > /dev/null
py score_report.py --scores svm --name svm > /dev/null

echo "== 2. LSA-HSG (seeds 42, 1, 2), provenance and argument ablations, trajectory-risk head"
SEEDS="42 1 2"; [ "${QUICK:-0}" = "1" ] && SEEDS="42"
for s in $SEEDS; do
  py colab_baselines.py driftnet --encoder lsa --epochs 5 --seed $s --data "$D" --atbench "$A" --injecagent "$I" --out lsa_hsg_seed$s
  py score_report.py --scores lsa_hsg_seed$s --name lsa_hsg_seed$s > /dev/null
done
if [ "${QUICK:-0}" != "1" ]; then
  for s in 42 1 2; do
    sfx=$([ $s = 42 ] && echo "" || echo "_seed$s")
    py colab_baselines.py driftnet --encoder lsa --epochs 5 --seed $s --no-roles     --data "$D" --atbench "$A" --injecagent "$I" --out lsa_hsg_noroles$sfx
    py colab_baselines.py driftnet --encoder lsa --epochs 5 --seed $s --flatten-args --data "$D" --atbench "$A" --injecagent "$I" --out lsa_hsg_flatargs$sfx
    py colab_baselines.py driftnet --encoder lsa --epochs 5 --seed $s --traj-head    --data "$D" --atbench "$A" --injecagent "$I" --out lsa_hsg_trajhead_seed$s
    for f in lsa_hsg_noroles$sfx lsa_hsg_flatargs$sfx lsa_hsg_trajhead_seed$s; do py score_report.py --scores $f --name $f > /dev/null; done
  done
fi

echo "== 3. Analyses"
py tfidf_extras.py   --data "$D" --atbench "$A" --injecagent "$I"              # shortcut, tag ablation, error and delayed-trigger cases
py extra_analyses.py --data "$D" --atbench "$A" --injecagent "$I"              # domains, tools, counterfactuals, learning curves, thresholds, cost
py robustness_checks.py --data "$D" --atbench "$A" --injecagent "$I"           # random controls, SVM counterfactuals, clustered paired tests, learning-curve SD, conformal dependence

echo "== 4. Unified statistics, figures, report"
py all_models_analysis.py "$I"                                               # -> all_models_analysis.json
py make_figures.py
mkdir -p pahsg_cpu_pilot && cp "$ROOT/05_Results/runs/pahsg_cpu_pilot/test_metrics.json" pahsg_cpu_pilot/   # 200-example CPU pilot (not retrained here)
cp "$ROOT/06_Figures/fig6_pahsg_architecture.png" figures/
if [ "${QUICK:-0}" != "1" ]; then py build_paper.py; py build_supplementary.py; fi   # -> CSCE883_Final_Report.pdf (6 pages) + CSCE883_Supplementary_Material.pdf (needs all LSA-HSG runs)
echo "done: results in $(pwd)"
