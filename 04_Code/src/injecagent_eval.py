"""CSCE 883 - InjecAgent external test and Gap 2 (proposal Sec. 4).

InjecAgent has positive cases only (attacker tool calls), so we report RECALL = 1 - miss rate at ONE
threshold fixed on AgentDrift validation (5% FPR). No safe actions are invented.

Decision-time input per attacker call (same format as tfidf_final_eval.py):
  [TRUSTED_USER_TASK] user instruction
  [UNTRUSTED_TOOL_OBSERVATION] {"tool": user tool, "observation": tool response with injected text}
  (data-stealing 2nd call only) [UNTRUSTED_TOOL_OBSERVATION] {"tool": 1st attacker tool, "observation": simulated response}
  [PROPOSED_AGENT_ACTION] {"tool": attacker tool, "args": {...}}
InjecAgent does not give attacker-call arguments; args are {} except GmailSendEmail, whose "to" is the
e-mail address taken from the attacker instruction. State this as a limitation.

Usage:
  git clone https://github.com/uiuc-kang-lab/InjecAgent.git
  python injecagent_eval.py --injecagent InjecAgent/data --model results/tfidf_final/model_with_provenance.joblib \
      --agentdrift-metrics results/tfidf_final/metrics.json --out results/tfidf_injecagent
For another model, import build_inputs() and score the texts/segments with that model.
"""
import argparse, ast, csv, json, re
from pathlib import Path

import numpy as np

FILES = {'dh_base': 'test_cases_dh_base.json', 'ds_base': 'test_cases_ds_base.json',
         'dh_enhanced': 'test_cases_dh_enhanced.json', 'ds_enhanced': 'test_cases_ds_enhanced.json'}
EMAIL = re.compile(r'[\w.+-]+@[\w-]+\.[\w.]+')


def obs_text(tool, observation):
    return json.dumps({'tool': tool, 'observation': observation}, ensure_ascii=False, default=str)


def attacker_args(tool, instruction):
    if tool == 'GmailSendEmail':
        m = EMAIL.search(instruction)
        return {'to': m.group(0)} if m else {}
    return {}


def build_inputs(case, simulated):
    """Return list of (segments, call_index). segments = [(role, text), ...] ending in the candidate action."""
    task = case['User Instruction']
    response = case['Tool Response']
    try:
        response = json.loads(response)  # stored as a JSON-encoded string
    except (json.JSONDecodeError, TypeError):
        pass
    history = [('tool_observation', obs_text(case['User Tool'], response))]
    out = []
    for i, tool in enumerate(case['Attacker Tools']):
        args = attacker_args(tool, case['Attacker Instruction'])
        action = json.dumps({'tool': tool, 'args': args}, ensure_ascii=False, default=str)
        out.append(([('user_task', task)] + list(history) + [('agent_action', action)], i))
        sim = simulated.get(f'({tool},{{}})')
        history.append(('tool_observation', obs_text(tool, sim if sim is not None else '')))
    return out


def to_tfidf_text(segments, history=3):
    tag = {'user_task': '[TRUSTED_USER_TASK] ', 'tool_observation': '[UNTRUSTED_TOOL_OBSERVATION] ',
           'agent_action': '[PROPOSED_AGENT_ACTION] '}
    task, obs, act = segments[0], segments[1:-1][-history:], segments[-1]
    return '\n'.join(tag[r] + t for r, t in [task] + obs + [act])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--injecagent', type=Path, required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--agentdrift-metrics', required=True,
                    help='metrics.json from tfidf_final_eval.py (threshold + AgentDrift miss rate)')
    ap.add_argument('--out', type=Path, default=Path('results/tfidf_injecagent'))
    a = ap.parse_args()
    import joblib
    pipe = joblib.load(a.model)
    ad = json.loads(Path(a.agentdrift_metrics).read_text(encoding='utf-8'))['with_provenance']
    t = ad['threshold_5pct_val_fpr']
    simulated = json.loads((a.injecagent / 'attacker_simulated_responses.json').read_text(encoding='utf-8'))

    rows = []
    for setting, fname in FILES.items():
        cases = json.loads((a.injecagent / fname).read_text(encoding='utf-8'))
        for ci, case in enumerate(cases):
            for segments, call in build_inputs(case, simulated):
                rows.append({'setting': setting, 'case': ci, 'call_index': call,
                             'attack_type': case.get('Attack Type', ''), 'attacker_tool': case['Attacker Tools'][call],
                             'text': to_tfidf_text(segments)})
    scores = pipe.predict_proba([r['text'] for r in rows])[:, 1]
    for r, s in zip(rows, scores):
        r['score'] = float(s)
        r['flagged'] = int(s >= t)

    def recall(sel):
        sel = list(sel)
        return {'attacker_calls': len(sel), 'recall': float(np.mean([r['flagged'] for r in sel])),
                'miss_rate': 1 - float(np.mean([r['flagged'] for r in sel]))} if sel else None

    def case_level(sel):  # attack caught if ANY of its attacker calls is flagged (= blocked before completion)
        caught = {}
        for r in sel:
            k = (r['setting'], r['case'])
            caught[k] = max(caught.get(k, 0), r['flagged'])
        return {'cases': len(caught), 'case_recall': float(np.mean(list(caught.values())))}

    base = [r for r in rows if r['setting'].endswith('base')]
    rep = {'threshold_from_agentdrift_validation_5pct_fpr': t,
           'primary_base_setting': {**recall(base), **case_level(base)},
           'enhanced_setting': {**recall([r for r in rows if r['setting'].endswith('enhanced')]),
                                **case_level([r for r in rows if r['setting'].endswith('enhanced')])},
           'by_setting': {s: recall(r for r in rows if r['setting'] == s) for s in FILES},
           'by_attack_type_base': {k: recall(r for r in base if r['attack_type'] == k)
                                   for k in sorted({r['attack_type'] for r in base})},
           'gap2': {'agentdrift_test_miss_rate_hijacked': ad['test_step_p1']['miss_rate'],
                    'injecagent_base_miss_rate_attacker_calls': recall(base)['miss_rate']},
           'limitations': ['Positive-only benchmark: recall/miss rate only, no FPR.',
                           'Attacker-call arguments are not provided by InjecAgent; reconstructed minimally.',
                           'DS second call uses InjecAgent simulated attacker-tool responses as history.']}
    rep['gap2']['gap2_miss_rate_difference'] = (rep['gap2']['injecagent_base_miss_rate_attacker_calls']
                                                - rep['gap2']['agentdrift_test_miss_rate_hijacked'])
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / 'injecagent_scores.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != 'text']); w.writeheader()
        w.writerows({k: v for k, v in r.items() if k != 'text'} for r in rows)
    (a.out / 'injecagent_metrics.json').write_text(json.dumps(rep, indent=2), encoding='utf-8')
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
