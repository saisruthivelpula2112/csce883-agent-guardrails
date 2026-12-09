# Publishing this folder as the public repository

The course asks for a public GitHub or GitLab link in the report. Follow these steps once.

1. On github.com, create a new **public** repository with no README, for example `csce883-agent-guardrails`.
2. Push from inside this folder. The largest file is under 50 MB, so Git LFS is not needed.

```bash
cd CSCE883_Final_Project_Submission
git init -b main
git add .
git commit -m "CSCE 883 final project: code, data, results, report, slides"
git remote add origin https://github.com/saisruthivelpula2112/csce883-agent-guardrails.git
git push -u origin main
```

3. Put the link in the report and rebuild both PDFs. The report reads the link from `REPO_URL`. The scripts run from the results folder that holds `all_models_analysis.json`, which is `05_Results/analysis/`, with `figures/` next to it:

```bash
cd 05_Results/analysis
ln -s ../../06_Figures figures 2>/dev/null; ln -s ../runs/pahsg_cpu_pilot pahsg_cpu_pilot 2>/dev/null
REPO_URL=https://github.com/saisruthivelpula2112/csce883-agent-guardrails python ../../04_Code/src/build_paper.py
REPO_URL=https://github.com/saisruthivelpula2112/csce883-agent-guardrails python ../../04_Code/src/build_supplementary.py
cp CSCE883_Final_Report.pdf CSCE883_Supplementary_Material.pdf ../../01_Report/
```

If you send me the link, I can rebuild the PDFs and the ZIP for you.
