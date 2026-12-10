# CSCE 883 final project: required deliverables

Sai Sruthi Velpula. Presentation: Thursday, December 10, 12:30 p.m.

| Required item | Where it is |
|---|---|
| **Report (6-8 pages, workshop format)** | `01_Report/CSCE883_Final_Report.pdf`: 7 pages; Abstract, Introduction, Related Work, Data, Methods, Experiments, Conclusion, Declaration of contributions, Code and data availability (repository link), References |
| **Supplementary material** | `01_Report/CSCE883_Supplementary_Material.pdf` (22 pages: all extended tables, calibration, threshold sensitivity, learning curves, case studies, statistical tests, cost) |
| **Declaration of contributions** | In the report (and on the cover of the supplementary): individual project; Sai Sruthi Velpula is the only group member |
| **Public repository** | This folder is the repository (README.md, .gitignore). Push steps: `99_Process_Notes/PUSH_TO_GITHUB.md`; the link goes into the report by rebuilding with `REPO_URL` set |
| **Code** | `04_Code/src/` (all experiment, evaluation and report scripts), `04_Code/pahsg/` (PA-HSG training code), `04_Code/notebooks/` (Colab training notebook, analysis record, one-shot GPU notebook). How to run: `REPRODUCIBILITY.md` |
| **Data or link to the data** | `08_Data/`: AgentDrift task-disjoint split, ATBench (1,000 records) and InjecAgent, with source links, licences and SHA-256 checksums in `08_Data/README.md` and `DATASETS.md` |
| **PPT for presentation** | `02_Presentation/CSCE883_Final_Presentation.pptx` (15 slides, 10 minutes, in the required order: problem statement, technical challenges, related work, approach and results, broader impact; also `.pdf`), 10-minute speaking notes `CSCE883_Presentation_Speaking_Notes.pdf` |

Point-by-point response to the reviews: `99_Process_Notes/REVIEW_RESPONSE.md`. Supporting material: `05_Results/` (every metric JSON and score CSV), `06_Figures/`, `07_Models/` (saved baseline and LSA-HSG weights), `03_Proposal/`, `SUBMISSION_CHECKLIST.md` (all 43 items with status).

Experiments still requiring a GPU (marked as pending in the report and slides, never reported as done): full-data PA-HSG training and evaluation, DriftNet with its MPNet encoder, Prompt Guard 2. All code for them is included and `04_Code/notebooks/CSCE883_Finish_GPU_Experiments.ipynb` runs them in one pass.
