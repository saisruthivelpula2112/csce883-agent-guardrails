r"""Frozen AgentDrift P1 evaluation. Never trains or tunes on test data.
Run from project root: python -u .\src\project_test.py
"""
import csv
import json
import hashlib
import importlib.util
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel
from sklearn.metrics import (precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, average_precision_score)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / 'models' / 'project_training'
THRESHOLD_FILE = ROOT / 'results' / 'project' / 'threshold_analysis.json'
TEST_FILE = ROOT / 'data' / 'agentdrift' / 'repository' / 'data_taskdisjoint' / 'test.jsonl'
OUT = ROOT / 'results' / 'project' / 'p1_test'


def load_training_module():
    path = ROOT / 'src' / 'project_train.py'
    spec = importlib.util.spec_from_file_location('project_train_frozen', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate():
    for path in (MODEL_DIR / 'config.json', MODEL_DIR / 'pahsg_heads.pt',
                 MODEL_DIR / 'lora_adapter' / 'adapter_config.json',
                 THRESHOLD_FILE, TEST_FILE):
        if not path.exists():
            raise FileNotFoundError(f'Required artifact missing: {path}')
    config = json.loads((MODEL_DIR / 'config.json').read_text(encoding='utf-8'))
    threshold_info = json.loads(THRESHOLD_FILE.read_text(encoding='utf-8'))
    threshold = float(threshold_info['five_percent_fpr_threshold']['threshold'])
    if not np.isfinite(threshold):
        raise ValueError('Nonfinite frozen threshold')
    module = load_training_module()
    if config['model_name'] != module.MODEL_NAME:
        raise ValueError('Model name mismatch with training code')
    examples, counts = module.read_examples(TEST_FILE)
    if not examples or len(set(x['label'] for x in examples)) != 2:
        raise ValueError('Test examples must include both classes')
    tokenizer_path = MODEL_DIR / 'tokenizer'
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    base = AutoModel.from_pretrained(config['model_name'])
    encoder = PeftModel.from_pretrained(base, str(MODEL_DIR / 'lora_adapter'), is_trainable=False)
    model = module.PAHSG(encoder, max_steps=int(config['max_steps']), hidden=int(config['hidden_size']))
    heads = torch.load(MODEL_DIR / 'pahsg_heads.pt', map_location='cpu', weights_only=True)
    for key in ('projection', 'role_embedding', 'position_embedding', 'hierarchy', 'action_head'):
        getattr(model, key).load_state_dict(heads[key], strict=True)
    model.eval()
    collate = module.make_collate(tokenizer, int(config['max_steps']), int(config['max_tokens']))
    loader = DataLoader(module.AgentDataset(examples), batch_size=1, shuffle=False, collate_fn=collate)
    scores = []
    with torch.inference_mode():
        for ids, attention, roles, valid, _ in loader:
            score = torch.sigmoid(model(ids, attention, roles, valid)).item()
            scores.append(score)
    labels = np.array([x['label'] for x in examples], dtype=int)
    scores = np.array(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(labels, predictions, labels=[0, 1]).ravel())
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary', zero_division=0)
    metrics = {
        'evaluation': 'HELD_OUT_AGENTDRIFT_P1', 'threshold_source': 'validation_only',
        'threshold': threshold, 'examples': len(examples),
        'label_counts': {str(k): int(v) for k, v in Counter(labels.tolist()).items()},
        'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
        'auroc': float(roc_auc_score(labels, scores)),
        'auprc': float(average_precision_score(labels, scores)),
        'fpr': fp / (fp + tn) if fp + tn else None,
        'miss_rate': fn / (fn + tp) if fn + tp else None,
        'confusion': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'checkpoint_sha256': hashlib.sha256((MODEL_DIR / 'pahsg_heads.pt').read_bytes()).hexdigest(),
        'limitations': [
            'Binary benign/hijacked target only; semantics need independent audit',
            'Not comparable to full-data baselines without matched protocol',
            'No ATBench transfer or conformal guarantee',
            'Model uses only two preceding tool observations'
        ]
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'test_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['trajectory_id', 'step_index', 'label', 'risk_score', 'prediction'])
        writer.writeheader()
        for example, score, pred in zip(examples, scores, predictions):
            writer.writerow({'trajectory_id': example['trajectory_id'], 'step_index': example['step_index'],
                             'label': example['label'], 'risk_score': float(score), 'prediction': int(pred)})
    (OUT / 'test_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2), flush=True)
    print('Saved to:', OUT, flush=True)


if __name__ == '__main__':
    evaluate()
