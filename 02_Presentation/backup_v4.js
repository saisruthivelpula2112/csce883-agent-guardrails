// Backup slides (not part of the 15-slide talk): shown only if asked during questions.
let s = slide('CONTENT', 'Backup: PA-HSG architecture (proposed model)',
  'Backup slide for questions. Each segment, the user task, up to six tool observations and the candidate call, starts with a typed provenance token and is encoded by DeBERTa-v3-base with LoRA. Role and position embeddings are added, and a causal transformer produces two outputs from the candidate position: the action head, the probability that this call is hijacked, and the trajectory-risk head, the probability that the trajectory is compromised. Both are trained jointly with class-weighted cross-entropy. The full-data run is 70 percent trained; the GPU runs are pending.', 'Backup');
img(s, 'fig6_pahsg_architecture.png', 2.1, 1.35, 9.1, 1007 / 1734, 'PA-HSG architecture with action and trajectory heads');
s = slide('CONTENT', 'Backup: metric definitions',
  'Backup slide for questions: the exact definitions used for each metric, as in the proposal.', 'Backup');
s.addTable([[H('Metric'), H('Definition')],
            ['Gap 1', 'AgentDrift test trajectory AUROC - ATBench injection-subset trajectory AUROC (max-pooled step scores, both sides)'],
            ['Gap 2', 'InjecAgent attacker-call miss rate - AgentDrift hijacked-action miss rate, same fixed threshold'],
            ['Threshold', 'One per model: 5% FPR on AgentDrift validation, reused on every benchmark'],
            ['Prevention', 'Alarm strictly before the first hijacked call (also reported: at the first hijacked call)'],
            ['Conformal miss / joint', 'P(ALLOW | unsafe) and P(ALLOW and unsafe), alpha = 0.05; ALLOW threshold from unsafe validation actions'],
            ['Recalibration', 'ALLOW threshold refit on 25/50/100 InjecAgent attacks; case-level splits; 200 repeats'],
            ['Paired tests', 'McNemar, plus bootstrap resampling whole trajectories (AgentDrift) and cases (InjecAgent)']],
  Object.assign(tableOpts(0.6, 1.45, 12.1, [2.6, 9.5]), { fontSize: 13 }));
(async () => {
  await pres.writeFile({ fileName: 'CSCE883_Backup_Slides.pptx' });
  await applyTheme('CSCE883_Backup_Slides.pptx', THEME);
  console.log('ok backup');
})();
