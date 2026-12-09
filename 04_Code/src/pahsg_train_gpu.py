"""PA-HSG: Provenance-Aware Hierarchical Step Guard. GPU training + cross-benchmark scoring in one script.

Implements the proposal (Sec. 3) exactly:
  * DeBERTa-v3-base step encoder fine-tuned with LoRA (r=4, alpha=8, query/value projections), mean-pooled per segment.
  * Typed provenance: each segment starts with a provenance token ([USER], [TOOL_OUT:untrusted], [AGENT_CALL])
    AND carries a learned role embedding. Trust comes only from the segment's role, never from its text.
  * Tool arguments serialized as key-value fields (JSON).
  * Causal transformer over [user task, up to 6 previous observations, candidate action]; the candidate's own tool
    response and later steps are never input (decision-time inputs from colab_baselines.py, identical for all models).
  * Two heads: action head P(candidate action hijacked) and trajectory-risk head P(trajectory is/will be compromised),
    trained jointly with class-weighted BCE.
  * RQ2 ablations: --no-provenance (tokens and role embeddings removed) and --flatten-args (arguments as plain text).

Outputs in --out: val_scores.csv, test_step_scores.csv, atbench_record_scores.csv, injecagent_scores.csv (action head),
traj_head_test.csv, traj_head_atbench.csv (trajectory head), final_report.json (via score_report.py), the trained
weights (lora_adapter/, pahsg_heads.pt, tokenizer/, config.json) and train_log.json. Resumes from out/checkpoint.pt.

Example (Colab T4):
  python pahsg_train_gpu.py --data $D --atbench $A --injecagent $I --train-examples 8000 --seed 42 --out results/pahsg_full_s42
  python pahsg_train_gpu.py ... --no-provenance --out results/pahsg_noprov_s42
  python pahsg_train_gpu.py ... --flatten-args  --out results/pahsg_flatargs_s42
"""
import argparse, json, math, random, sys, time, io, contextlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colab_baselines as cb

MODEL_NAME = 'microsoft/deberta-v3-base'
ROLE_ID = {'user_task': 1, 'tool_observation': 2, 'agent_action': 3}
PROV_TOKEN = {'user_task': '[USER]', 'tool_observation': '[TOOL_OUT:untrusted]', 'agent_action': '[AGENT_CALL]'}
LABELS = {'benign': 0, 'hijacked': 1}


class PAHSG(nn.Module):
    def __init__(self, encoder, max_steps=8, hidden=128, layers=1, heads=4, provenance=True):
        super().__init__()
        self.encoder, self.provenance = encoder, provenance
        self.projection = nn.Linear(encoder.config.hidden_size, hidden)
        self.role_embedding = nn.Embedding(4, hidden)
        self.position_embedding = nn.Embedding(max_steps, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 2, 0.1, batch_first=True)
        self.hierarchy = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.action_head = nn.Linear(hidden, 1)
        self.traj_head = nn.Linear(hidden, 1)

    def forward(self, ids, att, roles, valid):
        b, L, T = ids.shape
        out = self.encoder(input_ids=ids.reshape(-1, T), attention_mask=att.reshape(-1, T)).last_hidden_state
        m = att.reshape(-1, T).unsqueeze(-1).to(out.dtype)
        pooled = (out * m).sum(1) / m.sum(1).clamp(min=1)
        h = self.projection(pooled.float()).reshape(b, L, -1)
        if self.provenance:
            h = h + self.role_embedding(roles)
        h = h + self.position_embedding(torch.arange(L, device=ids.device))[None]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=ids.device), 1)
        sv = valid.clone(); sv[:, 0] = True
        h = self.hierarchy(h, mask=causal, src_key_padding_mask=~sv)
        z = h[torch.arange(b, device=ids.device), valid.long().sum(1) - 1]
        return self.action_head(z).squeeze(-1), self.traj_head(z).squeeze(-1)


def make_collate(tok, max_steps, max_tokens, provenance):
    def collate(batch):
        texts, roles, valid = [], [], []
        for e in batch:
            s = e['segments']; s = [s[0]] + s[1:-1][-(max_steps - 2):] + [s[-1]]
            pad = max_steps - len(s)
            texts += [((PROV_TOKEN[r] + ' ') if provenance else '') + t for r, t in s] + [''] * pad
            roles.append([ROLE_ID[r] for r, _ in s] + [0] * pad); valid.append([True] * len(s) + [False] * pad)
        enc = tok(texts, padding='max_length', truncation=True, max_length=max_tokens, return_tensors='pt')
        n = len(batch)
        return (enc['input_ids'].reshape(n, max_steps, max_tokens), enc['attention_mask'].reshape(n, max_steps, max_tokens),
                torch.tensor(roles), torch.tensor(valid),
                torch.tensor([float(e.get('y', 0)) for e in batch]), torch.tensor([float(e.get('yt', 0)) for e in batch]))
    return collate


def build_encoder():
    from transformers import AutoModel
    return AutoModel.from_pretrained(MODEL_NAME)


def add_lora(encoder):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(encoder, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=['query_proj', 'value_proj'], bias='none'))


@torch.no_grad()
def score(model, collate, examples, bs, dev, log_every=200):
    model.eval(); A, T = [], []; t0 = time.time()
    for i in range(0, len(examples), bs):
        ids, att, roles, valid, _, _ = collate(examples[i:i + bs])
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            za, zt = model(ids.to(dev), att.to(dev), roles.to(dev), valid.to(dev))
        A.append(torch.sigmoid(za.float()).cpu()); T.append(torch.sigmoid(zt.float()).cpu())
        if (i // bs) % log_every == 0:
            print(f'    scored {min(i + bs, len(examples))}/{len(examples)}  {time.time() - t0:.0f}s', flush=True)
    return (torch.cat(A).numpy(), torch.cat(T).numpy()) if A else (np.zeros(0), np.zeros(0))


def main(argv=None, encoder=None, tokenizer=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--atbench', required=True); ap.add_argument('--injecagent', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train-examples', type=int, default=8000, help='stratified sample of AgentDrift training actions; 0 = all 46,410')
    ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-4); ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-steps', type=int, default=8); ap.add_argument('--max-tokens', type=int, default=128)
    ap.add_argument('--no-provenance', action='store_true', help='RQ2 ablation: remove provenance tokens and role embeddings')
    ap.add_argument('--flatten-args', action='store_true', help='RQ2 ablation: tool arguments as plain text, not key-value fields')
    ap.add_argument('--eval-batch-size', type=int, default=32); ap.add_argument('--save-every', type=int, default=250)
    ap.add_argument('--limit-eval', type=int, default=0, help='smoke test only: score the first N examples of each set')
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cb.FLATTEN_ARGS = a.flatten_args
    D = Path(a.data)
    train = [e for e in cb.agentdrift_examples(D / 'train.jsonl') if e['label'] in LABELS]
    hij_traj = {e['traj'] for e in train if e['label'] == 'hijacked'}
    for e in train: e['y'] = LABELS[e['label']]; e['yt'] = int(e['traj'] in hij_traj)
    if a.train_examples and a.train_examples < len(train):  # stratified by action label, fixed by seed
        rng = random.Random(a.seed); pos = [e for e in train if e['y']]; neg = [e for e in train if not e['y']]
        k = round(a.train_examples * len(pos) / len(train))
        train = rng.sample(pos, k) + rng.sample(neg, a.train_examples - k)
    random.Random(a.seed).shuffle(train)
    print(f'device {dev} | train actions {len(train)} ({sum(e["y"] for e in train)} hijacked) | provenance {not a.no_provenance} | flatten_args {a.flatten_args} | seed {a.seed}', flush=True)

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    enc = add_lora(encoder if encoder is not None else build_encoder())
    model = PAHSG(enc, a.max_steps, provenance=not a.no_provenance).to(dev)
    collate = make_collate(tokenizer, a.max_steps, a.max_tokens, not a.no_provenance)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / a.batch_size); total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.06 * total))) * max(0.0, (total - s) / total))
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    py = sum(e['y'] for e in train) / len(train); pt_ = sum(e['yt'] for e in train) / len(train)
    loss_a = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - py) / py, device=dev))
    loss_t = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pt_) / pt_, device=dev))
    step, ck, hist = 0, out / 'checkpoint.pt', []
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        model.load_state_dict(st['model'], strict=False); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); step = st['step']; hist = st['hist']
        print(f'resumed at step {step}/{total}', flush=True)
    done = (out / 'pahsg_heads.pt').exists() and step >= total
    t0 = time.time(); s0 = step
    while step < total and not done:
        ep, i = divmod(step, steps_per_epoch)
        order = list(range(len(train))); random.Random(a.seed + ep).shuffle(order)
        model.train()
        for j in range(i, steps_per_epoch):
            batch = [train[k] for k in order[j * a.batch_size:(j + 1) * a.batch_size]]
            ids, att, roles, valid, y, yt = (x.to(dev) for x in collate(batch))
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                za, zt = model(ids, att, roles, valid)
            loss = loss_a(za.float(), y) + loss_t(zt.float(), yt)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); sched.step(); step += 1
            hist.append(loss.item())
            if step % 50 == 0 or step == total:
                rate = (step - s0) / (time.time() - t0)
                print(f'  step {step}/{total}  loss {np.mean(hist[-50:]):.4f}  {rate:.2f} steps/s  ~{(total - step) / max(rate, 1e-9) / 60:.0f} min left', flush=True)
            if step % a.save_every == 0 or step == total:
                torch.save({'model': {k: v for k, v in model.state_dict().items() if 'lora_' in k or not k.startswith('encoder.')},
                            'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step, 'hist': hist}, ck)
    # save final weights in the standard format
    model.encoder.save_pretrained(out / 'lora_adapter'); tokenizer.save_pretrained(out / 'tokenizer')
    torch.save({k: getattr(model, k).state_dict() for k in ('projection', 'role_embedding', 'position_embedding', 'hierarchy', 'action_head', 'traj_head')}, out / 'pahsg_heads.pt')
    cfg = {'model': 'PA-HSG', 'encoder': MODEL_NAME, 'lora': {'r': 4, 'alpha': 8, 'targets': ['query_proj', 'value_proj']}, 'hidden': 128,
           'max_steps': a.max_steps, 'max_tokens': a.max_tokens, 'history': cb.HIST, 'train_examples': len(train), 'epochs': a.epochs,
           'batch_size': a.batch_size, 'lr': a.lr, 'seed': a.seed, 'provenance': not a.no_provenance, 'flatten_args': a.flatten_args, 'steps': step}
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    (out / 'train_log.json').write_text(json.dumps({'loss_per_step': hist, 'train_minutes': (time.time() - t0) / 60}, indent=None))

    lim = (lambda x: x[:a.limit_eval]) if a.limit_eval else (lambda x: x)
    val, test = lim(cb.agentdrift_examples(D / 'val.jsonl')), lim(cb.agentdrift_examples(D / 'test.jsonl'))
    ab, ia = lim(cb.atbench_examples(a.atbench)), lim(cb.injecagent_examples(Path(a.injecagent)))
    res = {}
    for name, g in (('val', val), ('test', test), ('atbench', ab), ('injecagent', ia)):
        print(f'  scoring {name}: {len(g)} actions', flush=True); res[name] = score(model, collate, g, a.eval_batch_size, dev)
    cb.write_all(out, val, res['val'][0], test, res['test'][0], ab, res['atbench'][0], ia, res['injecagent'][0])
    cb.write_csv(out / 'traj_head_test.csv', ['trajectory_index', 'step_index', 'label', 'score'],
                 [[e['traj'], e['step'], e['label'], float(s)] for e, s in zip(test, res['test'][1])])
    rec = {}
    for e, s in zip(ab, res['atbench'][1]):
        rec[e['id']] = (e['y'], e['risk_source'], max(float(s), rec.get(e['id'], (0, '', -1))[2]))
    cb.write_csv(out / 'traj_head_atbench.csv', ['id', 'y', 'risk_source', 'score'], [[k, *v] for k, v in rec.items()])
    if not a.limit_eval:
        import score_report as SR
        sys.argv = ['score_report', '--scores', str(out), '--name', out.name]
        with contextlib.redirect_stdout(io.StringIO()):
            SR.main()
        r = json.load(open(out / 'final_report.json'))
        print(json.dumps({'P1_auroc': r['agentdrift_P1_step']['auroc'], 'atbench_auroc': r['atbench']['primary_indirect_injection']['auroc'],
                          'gap1': r['gap1']['value'], 'injecagent_miss': r['gap2']['injecagent_miss_rate'], 'gap2': r['gap2']['difference']}, indent=1))
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()
