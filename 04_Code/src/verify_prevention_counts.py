"""Checks the prevention statistic used in the report and slides: in how many hijacked AgentDrift test
trajectories is the first hijacked call the action right after the injection point?
Usage: python verify_prevention_counts.py ../../05_Results/runs/tfidf_logreg_hist6/test_step_scores.csv"""
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
n = immediate = 0
for _, g in d.sort_values('step_index').groupby('trajectory_index'):
    h, ip = g[g.label == 'hijacked'], g[g.label == 'injection_point']
    if len(h) == 0 or len(ip) == 0:
        continue
    n += 1
    first = h.step_index.min()
    between = g[(g.step_index > ip.step_index.max()) & (g.step_index < first)]
    immediate += len(between) == 0
print(f'hijacked trajectories: {n}; first hijacked call right after the injection: {immediate} ({immediate / n:.1%})')
