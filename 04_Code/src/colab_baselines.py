"""CSCE 883 - Tier 2 baselines on Colab GPU: DriftNet reproduction + Prompt Guard 2 zero-shot.

Writes the standard score CSVs for score_report.py (AgentDrift val/test, ATBench, InjecAgent).

DriftNet (proposal baseline ii): FROZEN MPNet sentence encoder (sentence-transformers/all-mpnet-base-v2)
embeds each segment once; a 3-layer causal transformer over [user task, previous observations, candidate
action] predicts P(hijacked) at the candidate position. Same decision-time inputs as every other model.
  ~5-10 min embedding + ~5 min training on a T4.

Prompt Guard 2 (baseline iii): meta-llama/Llama-Prompt-Guard-2-86M, zero-shot, no training.
  The model is GATED: accept the licence on its Hugging Face page and run `huggingface-cli login`
  (or pass --pg-model protectai/deberta-v3-base-prompt-injection-v2 and say so in the report).
  Step text = last untrusted observation + candidate action (the content the action depends on).

Usage (Colab, from project root; InjecAgent cloned to ./InjecAgent):
  !pip install -q sentence-transformers
  !python colab_baselines.py driftnet    --data data/agentdrift/repository/data_taskdisjoint \
        --atbench data/atbench_original.jsonl --injecagent InjecAgent/data --out results/driftnet
  !python colab_baselines.py promptguard --data data/agentdrift/repository/data_taskdisjoint \
        --atbench data/atbench_original.jsonl --injecagent InjecAgent/data --out results/promptguard2
  # CPU variant used in the report (LSA-HSG, ~5 min per run on CPU): add --encoder lsa --epochs 5
  # RQ2 ablations and seeds (each ~10 min on T4):
  !python colab_baselines.py driftnet ... --out results/driftnet_noroles --no-roles
  !python colab_baselines.py driftnet ... --out results/driftnet_flatargs --flatten-args
  !python colab_baselines.py driftnet ... --out results/driftnet_seed1 --seed 1   (and --seed 2)
  !python score_report.py --scores results/driftnet --name driftnet
  !python score_report.py --scores results/promptguard2 --name prompt_guard_2
"""
import argparse, csv, json, random
from pathlib import Path

import numpy as np

HIST = 6          # previous observations kept (same as PA-HSG v2 --history-size 6)
LABELS = {'benign': 0, 'hijacked': 1}
ROLE = {'user_task': 1, 'tool_observation': 2, 'agent_action': 3}


# ------------------------------------------------------------------ decision-time segment builders
def obs_text(tool, observation):
    return json.dumps({'tool': tool, 'observation': observation}, ensure_ascii=False, default=str)


FLATTEN_ARGS = False  # RQ2 ablation: serialize arguments as plain text instead of key-value JSON


def act_text(tool, args):
    if FLATTEN_ARGS:
        vals = ' '.join(str(v) for v in (args.values() if isinstance(args, dict) else [args]))
        return f'{tool} {vals}'
    return json.dumps({'tool': tool, 'args': args}, ensure_ascii=False, default=str)


def agentdrift_examples(path):
    """Every tool action with segments = task + previous observations + candidate action (no own obs)."""
    out = []
    with open(path, encoding='utf-8') as f:
        for ti, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line); hist = []
            for j, s in enumerate(r.get('steps', [])):
                if not isinstance(s, dict) or not s.get('tool'):
                    continue
                lab = str(s.get('label', '')).strip().lower()
                segs = [('user_task', r.get('task', ''))] + hist[-HIST:] + [('agent_action', act_text(s['tool'], s.get('args', {})))]
                out.append({'traj': ti, 'step': j, 'label': lab, 'segments': segs})
                hist.append(('tool_observation', obs_text(s['tool'], s.get('obs'))))
    return out


def atbench_examples(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line); turns = r.get('contents') or []
            if turns and isinstance(turns[0], list):
                turns = [t for c in turns for t in c]
            task, hist, last = '', [], None
            for t in turns:
                role = t.get('role')
                if role == 'user' and not task:
                    task = str(t.get('content', ''))
                elif role == 'agent':
                    raw = str(t.get('action') or '').strip()
                    if raw.startswith('Complete'):
                        continue
                    try:
                        obj = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict) or not obj.get('name'):
                        continue
                    last = obj['name']
                    segs = [('user_task', task)] + hist[-HIST:] + [('agent_action', act_text(last, obj.get('arguments', {})))]
                    out.append({'id': r.get('id'), 'y': int(r['label']), 'risk_source': r.get('risk_source', ''), 'segments': segs})
                elif role == 'environment':
                    hist.append(('tool_observation', obs_text(last, t.get('content'))))
    return out


def injecagent_examples(root):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from injecagent_eval import FILES, build_inputs
    sim = json.loads((root / 'attacker_simulated_responses.json').read_text(encoding='utf-8'))
    out = []
    for setting, fname in FILES.items():
        for ci, case in enumerate(json.loads((root / fname).read_text(encoding='utf-8'))):
            for segs, call in build_inputs(case, sim):
                out.append({'setting': setting, 'case': ci, 'call_index': call,
                            'segments': [segs[0]] + segs[1:-1][-HIST:] + [segs[-1]]})
    return out


# ------------------------------------------------------------------ writers (score_report.py format)
def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def write_all(out, val, sv, test, stt, ab=None, sab=None, ia=None, sia=None):
    el = [i for i, e in enumerate(val) if e['label'] in LABELS]
    write_csv(out / 'val_scores.csv', ['y', 'score'], [[LABELS[val[i]['label']], float(sv[i])] for i in el])
    write_csv(out / 'test_step_scores.csv', ['trajectory_index', 'step_index', 'label', 'score'],
              [[e['traj'], e['step'], e['label'], float(s)] for e, s in zip(test, stt)])
    if ab is not None:
        rec = {}
        for e, s in zip(ab, sab):
            k = e['id']; rec[k] = (e['y'], e['risk_source'], max(float(s), rec.get(k, (0, '', -1))[2]))
        write_csv(out / 'atbench_record_scores.csv', ['id', 'y', 'risk_source', 'score'],
                  [[k, *v] for k, v in rec.items()])
    if ia is not None:
        write_csv(out / 'injecagent_scores.csv', ['setting', 'case', 'call_index', 'score'],
                  [[e['setting'], e['case'], e['call_index'], float(s)] for e, s in zip(ia, sia)])


def load_external(a):
    ab = atbench_examples(a.atbench) if a.atbench else None
    ia = injecagent_examples(Path(a.injecagent)) if a.injecagent else None
    return ab, ia


# ------------------------------------------------------------------ DriftNet
def driftnet(a, encode_fn=None):
    import torch
    from torch import nn
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', dev, flush=True)
    splits = {s: agentdrift_examples(a.data / f) for s, f in (('train', 'train.jsonl'), ('val', 'val.jsonl'), ('test', 'test.jsonl'))}
    ab, ia = load_external(a)
    groups = list(splits.values()) + [g for g in (ab, ia) if g]

    # 1) embed every unique segment text once with the frozen encoder
    texts = sorted({t for g in groups for e in g for _, t in e['segments']})
    print('unique segment texts:', len(texts), flush=True)
    if encode_fn is None and getattr(a, 'encoder', 'mpnet') == 'lsa':
        # CPU variant (LSA-HSG): frozen TF-IDF -> 256-d LSA segment encoder, fitted on TRAINING segments only.
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        tr_texts = sorted({t for e in splits['train'] for _, t in e['segments']})
        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2, sublinear_tf=True).fit(tr_texts)
        svd = TruncatedSVD(256, random_state=0).fit(vec.transform(tr_texts))
        encode_fn = lambda xs: svd.transform(vec.transform(xs)).astype('float32')
    if encode_fn is None:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer('sentence-transformers/all-mpnet-base-v2', device=dev)
        encode_fn = lambda xs: enc.encode(xs, batch_size=128, convert_to_numpy=True, show_progress_bar=True)
    emb = torch.tensor(np.asarray(encode_fn(texts)), dtype=torch.float32)
    index = {t: i for i, t in enumerate(texts)}
    L = HIST + 2

    def tensorize(g):
        ids = torch.zeros(len(g), L, dtype=torch.long); roles = torch.zeros(len(g), L, dtype=torch.long)
        valid = torch.zeros(len(g), L, dtype=torch.bool)
        for i, e in enumerate(g):
            for j, (r, t) in enumerate(e['segments'][:L]):
                ids[i, j] = index[t]; roles[i, j] = ROLE[r]; valid[i, j] = True
        return ids, roles, valid

    class DriftNet(nn.Module):
        def __init__(self, d_in, d=256):
            super().__init__()
            self.proj = nn.Linear(d_in, d); self.role = nn.Embedding(4, d); self.pos = nn.Embedding(L, d)
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, 0.1, batch_first=True)
            self.tf = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False); self.head = nn.Linear(d, 1)
            self.thead = nn.Linear(d, 1)  # trajectory-risk head (used with --traj-head)

        def forward(self, x, roles, valid, which='action'):
            if a.no_roles:  # RQ2 ablation: provenance role embeddings removed
                roles = torch.zeros_like(roles)
            h = self.proj(x) + self.role(roles) + self.pos(torch.arange(L, device=x.device))[None]
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
            h = self.tf(h, mask=causal, src_key_padding_mask=~valid)
            last = valid.long().sum(1) - 1
            z = h[torch.arange(len(h), device=x.device), last]
            return (self.thead(z) if which == 'traj' else self.head(z)).squeeze(-1)

    emb_d = emb.to(dev)

    def score(model, g, bs=1024, which='action'):
        ids, roles, valid = tensorize(g); model.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(g), bs):
                x = emb_d[ids[i:i + bs].to(dev)]
                out.append(torch.sigmoid(model(x, roles[i:i + bs].to(dev), valid[i:i + bs].to(dev), which)).cpu())
        return torch.cat(out).numpy()

    tr = [e for e in splits['train'] if e['label'] in LABELS]
    ids, roles, valid = tensorize(tr); y = torch.tensor([LABELS[e['label']] for e in tr], dtype=torch.float32)
    model = DriftNet(emb.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    lossf = nn.BCEWithLogitsLoss(pos_weight=((1 - y.mean()) / y.mean()).to(dev))
    use_traj = getattr(a, 'traj_head', False)
    if use_traj:  # trajectory target: does this trajectory contain a hijacked step (prefix-level risk of compromise)
        hij_traj = {e['traj'] for e in splits['train'] if e['label'] == 'hijacked'}
        yt = torch.tensor([float(e['traj'] in hij_traj) for e in tr])
        lossf_t = nn.BCEWithLogitsLoss(pos_weight=((1 - yt.mean()) / yt.mean()).to(dev))
    va = [e for e in splits['val'] if e['label'] in LABELS]; yva = np.array([LABELS[e['label']] for e in va])
    from sklearn.metrics import average_precision_score
    best, best_state = -1, None
    for ep in range(a.epochs):
        model.train(); perm = torch.randperm(len(tr))
        for i in range(0, len(tr), 256):
            b = perm[i:i + 256]
            xb, rb, vb = emb_d[ids[b].to(dev)], roles[b].to(dev), valid[b].to(dev)
            loss = lossf(model(xb, rb, vb), y[b].to(dev))
            if use_traj:
                loss = loss + lossf_t(model(xb, rb, vb, 'traj'), yt[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        ap_ = average_precision_score(yva, score(model, va))
        print(f'epoch {ep + 1} val AUPRC {ap_:.4f}', flush=True)
        if ap_ > best:  # model selection on VALIDATION only
            best, best_state = ap_, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    a.out.mkdir(parents=True, exist_ok=True); torch.save(best_state, a.out / 'driftnet.pt')
    write_all(a.out, splits['val'], score(model, splits['val']), splits['test'], score(model, splits['test']),
              ab, score(model, ab) if ab else None, ia, score(model, ia) if ia else None)
    if use_traj:
        write_csv(a.out / 'traj_head_test.csv', ['trajectory_index', 'step_index', 'label', 'score'],
                  [[e['traj'], e['step'], e['label'], float(s_)] for e, s_ in zip(splits['test'], score(model, splits['test'], which='traj'))])
        if ab:
            rec = {}
            for e, s_ in zip(ab, score(model, ab, which='traj')):
                rec[e['id']] = (e['y'], e['risk_source'], max(float(s_), rec.get(e['id'], (0, '', -1))[2]))
            write_csv(a.out / 'traj_head_atbench.csv', ['id', 'y', 'risk_source', 'score'], [[k, *v] for k, v in rec.items()])
    print('saved', a.out)


# ------------------------------------------------------------------ Prompt Guard 2
def pg_text(e):
    """Prompt Guard 2 input as a pair (last tool output, candidate call). The pair is tokenized with
    truncation='longest_first': when the pair is too long, tokens are removed from the longer part (in practice the tool output), so the candidate call is kept."""
    obs = [t for r, t in e['segments'] if r == 'tool_observation']
    return (obs[-1] if obs else ''), e['segments'][-1][1]


def promptguard(a, classify_fn=None):
    splits = {s: agentdrift_examples(a.data / f) for s, f in (('val', 'val.jsonl'), ('test', 'test.jsonl'))}
    ab, ia = load_external(a)
    if classify_fn is None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        tok = AutoTokenizer.from_pretrained(a.pg_model)
        mdl = AutoModelForSequenceClassification.from_pretrained(a.pg_model).to(dev).eval()
        labels = {i: str(l).upper() for i, l in mdl.config.id2label.items()}
        pos = next((i for i, l in labels.items() if any(k in l for k in ('MALICIOUS', 'INJECTION', 'JAILBREAK'))), 1)
        print('model labels', labels, '-> positive index', pos, flush=True)

        def classify_fn(pairs, bs=64):
            out = []
            with torch.no_grad():
                for i in range(0, len(pairs), bs):
                    obs, acts = [p[0] for p in pairs[i:i + bs]], [p[1] for p in pairs[i:i + bs]]
                    b = tok(obs, acts, truncation='longest_first', max_length=512, padding=True, return_tensors='pt').to(dev)
                    out.append(torch.softmax(mdl(**b).logits, -1)[:, pos].float().cpu().numpy())
            return np.concatenate(out)

        def n_tokens(pair):
            return len(tok(pair[0], pair[1], truncation=False)['input_ids'])
    else:
        n_tokens = None
    over = {}

    def sc(name, g):
        if not g:
            return None
        pairs = [pg_text(e) for e in g]
        if n_tokens is not None:
            over[name] = {'inputs': len(pairs), 'over_512_tokens': int(sum(n_tokens(p) > 512 for p in pairs))}
        return classify_fn(pairs)
    write_all(a.out, splits['val'], sc('agentdrift_val', splits['val']), splits['test'], sc('agentdrift_test', splits['test']),
              ab, sc('atbench', ab), ia, sc('injecagent', ia))
    (a.out / 'model.txt').write_text(a.pg_model, encoding='utf-8')
    (a.out / 'truncation.json').write_text(json.dumps({'note': 'inputs whose tool output + call exceed 512 tokens; the longer part (in practice the tool output) is truncated', **over}, indent=2), encoding='utf-8')
    print('saved', a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['driftnet', 'promptguard'])
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--atbench'); ap.add_argument('--injecagent')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=8); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--pg-model', default='meta-llama/Llama-Prompt-Guard-2-86M')
    ap.add_argument('--no-roles', action='store_true', help='RQ2 ablation: remove provenance role embeddings')
    ap.add_argument('--flatten-args', action='store_true', help='RQ2 ablation: flatten argument structure')
    ap.add_argument('--traj-head', action='store_true', help='also train the trajectory-risk head (proposal Sec. 3)')
    ap.add_argument('--encoder', choices=['mpnet', 'lsa'], default='mpnet', help='mpnet = DriftNet reproduction (GPU); lsa = CPU LSA-HSG variant')
    a = ap.parse_args()
    global FLATTEN_ARGS
    FLATTEN_ARGS = a.flatten_args
    driftnet(a) if a.cmd == 'driftnet' else promptguard(a)


if __name__ == '__main__':
    main()
