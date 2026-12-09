"""Cross-benchmark evaluation of a trained PA-HSG checkpoint (DeBERTa-v3 + LoRA + hierarchical heads).

Scores AgentDrift validation/test, ATBench and InjecAgent with the SAME decision-time inputs as every other model
(colab_baselines.py example builders: user task + up to 6 previous observations + candidate action) and writes the
four standard files, so score_report.py computes P1, Gap 1, Gap 2, conformal control and the security metrics exactly
as for the baselines.

Inputs (one of):
  --model-dir DIR      folder written at the end of training: lora_adapter/, pahsg_heads.pt, tokenizer/ (and config.json)
  --checkpoint FILE    a resumable training_state.pt; its model weights are loaded (key name auto-detected)

Usage on Colab (GPU), from the folder that holds project_train.py and colab_baselines.py:
  python pahsg_cross_benchmark_eval.py --model-dir /content/drive/MyDrive/CSCE883_Colab/pahsg_colab_v2_full_seed42 \
      --data data/agentdrift/repository/data_taskdisjoint --atbench data/atbench_original.jsonl \
      --injecagent InjecAgent/data --out results/pahsg
  python score_report.py --scores results/pahsg --name pahsg
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'pahsg', HERE.parent / 'src'):
    sys.path.insert(0, str(p))
import colab_baselines as cb          # example builders and write_all (shared with all other models)
import project_train as pt            # PAHSG model class, LoRA set-up, collate and role ids used in training


def build(max_steps, encoder=None):
    if encoder is None:
        return pt.build_model(max_steps)
    from peft import LoraConfig, get_peft_model
    enc = get_peft_model(encoder, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=['query_proj', 'value_proj'], bias='none'))
    return pt.PAHSG(enc, max_steps=max_steps)


def load_weights(model, a):
    report = {}
    if a.model_dir:
        md = Path(a.model_dir)
        from peft import set_peft_model_state_dict
        ad = md / 'lora_adapter'
        f = ad / 'adapter_model.safetensors'
        if f.exists():
            from safetensors.torch import load_file
            sd = load_file(str(f))
        else:
            sd = torch.load(ad / 'adapter_model.bin', map_location='cpu')
        res = set_peft_model_state_dict(model.encoder, sd)
        report['lora_unexpected_keys'] = len(getattr(res, 'unexpected_keys', []) or [])
        if report['lora_unexpected_keys'] and not getattr(a, 'allow_partial', False):
            raise RuntimeError(f"{report['lora_unexpected_keys']} LoRA adapter keys did not load; refusing to score with an untrained adapter")
        heads = torch.load(md / 'pahsg_heads.pt', map_location='cpu')
        alias = {'role_embeddings': 'role_embedding', 'position_embeddings': 'position_embedding'}  # older naming
        heads = {alias.get(k, k): v for k, v in heads.items()}
        for name in ('projection', 'role_embedding', 'position_embedding', 'hierarchy', 'action_head'):
            getattr(model, name).load_state_dict(heads[name])
        report['heads'] = 'loaded'
    else:
        st = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        sd = next((st[k] for k in ('model', 'model_state_dict', 'state_dict', 'model_state') if isinstance(st, dict) and k in st), st)
        res = model.load_state_dict(sd, strict=False)
        report['missing_keys'] = len(res.missing_keys); report['unexpected_keys'] = len(res.unexpected_keys)
        trainable = [k for k in res.missing_keys if 'lora_' in k or not k.startswith('encoder.')]
        if trainable:
            raise RuntimeError(f'checkpoint lacks trained weights, e.g. {trainable[:5]}')
    return report


@torch.no_grad()
def score(model, tok, examples, max_steps, max_tokens, bs, dev):
    collate = pt.make_collate(tok, max_steps, max_tokens)
    out = []; t0 = time.time()
    for i in range(0, len(examples), bs):
        batch = [{'segments': e['segments'], 'label': 0} for e in examples[i:i + bs]]
        ids, att, roles, valid, _ = collate(batch)
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            z = model(ids.to(dev), att.to(dev), roles.to(dev), valid.to(dev))
        out.append(torch.sigmoid(z.float()).cpu())
        if (i // bs) % 200 == 0:
            print(f'  {i + len(batch)}/{len(examples)}  {time.time() - t0:.0f}s', flush=True)
    return torch.cat(out).numpy() if out else np.zeros(0)


def main(argv=None, encoder=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--model-dir'); g.add_argument('--checkpoint')
    ap.add_argument('--data', required=True); ap.add_argument('--atbench'); ap.add_argument('--injecagent')
    ap.add_argument('--out', default='results/pahsg'); ap.add_argument('--max-steps', type=int, default=8)
    ap.add_argument('--max-tokens', type=int, default=128); ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--tokenizer', default=None, help='default: <model-dir>/tokenizer or microsoft/deberta-v3-base')
    ap.add_argument('--limit', type=int, default=0, help='score only the first N examples per set (smoke test)')
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tk = a.tokenizer or (str(Path(a.model_dir) / 'tokenizer') if a.model_dir and (Path(a.model_dir) / 'tokenizer').exists() else pt.MODEL_NAME)
    tok = AutoTokenizer.from_pretrained(tk)
    if a.model_dir:  # the saved position table fixes the number of segments the model was trained with
        h = torch.load(Path(a.model_dir) / 'pahsg_heads.pt', map_location='cpu')
        pe = h.get('position_embedding', h.get('position_embeddings'))['weight']
        if pe.shape[0] != a.max_steps:
            print(f'note: checkpoint was trained with max_steps={pe.shape[0]}; using it instead of {a.max_steps}', flush=True)
            a.max_steps = pe.shape[0]
    model = build(a.max_steps, encoder)
    rep = load_weights(model, a); print('weights:', rep, flush=True)
    model.to(dev).eval()
    cb.FLATTEN_ARGS = False
    lim = (lambda x: x[:a.limit]) if a.limit else (lambda x: x)
    D = Path(a.data)
    val, test = lim(cb.agentdrift_examples(D / 'val.jsonl')), lim(cb.agentdrift_examples(D / 'test.jsonl'))
    ab = lim(cb.atbench_examples(a.atbench)) if a.atbench else None
    ia = lim(cb.injecagent_examples(Path(a.injecagent))) if a.injecagent else None
    S = lambda name, g: (print(f'{name}: {len(g)} actions', flush=True), score(model, tok, g, a.max_steps, a.max_tokens, a.batch_size, dev))[1]
    sv, st = S('AgentDrift val', val), S('AgentDrift test', test)
    sab = S('ATBench', ab) if ab else None
    sia = S('InjecAgent', ia) if ia else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cb.write_all(out, val, sv, test, st, ab, sab, ia, sia)
    (out / 'model.json').write_text(json.dumps({'model': 'PA-HSG', 'source': a.model_dir or a.checkpoint, 'max_steps': a.max_steps,
                                                'max_tokens': a.max_tokens, 'history': cb.HIST, 'limit': a.limit, 'weights': rep}, indent=2))
    print('saved', out, '-> now run: python score_report.py --scores', out, '--name pahsg')


if __name__ == '__main__':
    main()
