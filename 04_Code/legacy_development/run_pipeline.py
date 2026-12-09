#!/usr/bin/env python3
"""CSCE883 reproducible CPU pipeline; run from project root."""
import argparse, csv, hashlib, json, math, os, pickle, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data'/'agentdrift'/'repository'/'data_taskdisjoint'
OUT=ROOT/'results'/'agentdrift_cpu_pipeline'
MODELS=ROOT/'models'/'agentdrift_cpu_pipeline'
SPLITS={'train':'train.jsonl','validation':'val.jsonl','test':'test.jsonl'}
EXPECTED={'train':9081,'validation':1733,'test':1722}
LABELS={'benign','injection_point','hijacked','failed_injection'}

def write_json(p,x):
 p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(p)
def load_records(split):
 p=RAW/SPLITS[split]
 if not p.exists(): raise FileNotFoundError(f'Missing {p}; clone official AgentDrift repository first')
 with p.open(encoding='utf-8') as f:
  for line_no,line in enumerate(f,1):
   if line.strip():
    try: yield json.loads(line)
    except Exception as e: raise ValueError(f'{p}:{line_no}: {e}') from e

def audit():
 report={}; keys=Counter(); examples={}; ids={}; task_ids={}
 for split in SPLITS:
  counts=Counter(); tools=Counter(); n=0; missing=0; ids[split]=set(); task_ids[split]=set()
  for idx,rec in enumerate(load_records(split)):
   n+=1; keys.update(rec.keys()); steps=rec.get('steps')
   if not isinstance(steps,list): missing+=1; continue
   for s in steps:
    if not isinstance(s,dict): continue
    counts[str(s.get('label','<missing>'))]+=1
    tools[str(s.get('tool',''))]+=1
   for field in ('trajectory_id','trace_id','episode_id','id'):
    if field in rec: ids[split].add(str(rec[field])); break
   for field in ('task_id','task_family','task_template_id'):
    if field in rec: task_ids[split].add(str(rec[field])); break
   if idx==0:
    examples[split]={'record_keys':list(rec),'world_keys':list(rec.get('world',{})) if isinstance(rec.get('world'),dict) else [],'step_keys':list(steps[0]) if steps and isinstance(steps[0],dict) else []}
  if n!=EXPECTED[split]: print(f'WARNING: {split} count {n} differs from proposal {EXPECTED[split]}')
  report[split]={'trajectories':n,'step_labels':dict(counts),'top_tools':tools.most_common(12),'missing_steps':missing,'structure':examples.get(split)}
  print(split,n,dict(counts))
 report['overlap']={}
 for a,b in [('train','validation'),('train','test'),('validation','test')]:
  report['overlap'][f'{a}-{b}']={'trajectory_id_overlap':len(ids[a]&ids[b]) if ids[a] and ids[b] else None,'task_id_overlap':len(task_ids[a]&task_ids[b]) if task_ids[a] and task_ids[b] else None}
 report['warnings']=['Record-count and ID checks do NOT prove task-disjointness; verify official split generation.','Step labels may be post-hoc; inspect label definitions before treating as pre-execution ground truth.','Original user request is not assumed to be available; do not serialize entire world metadata.']
 write_json(OUT/'audit.json',report)
 return report

def text_json(v): return json.dumps(v,sort_keys=True,ensure_ascii=False,default=str)
def build(split,mode):
 # Historical baseline only: no claim that all features or labels match the approved pre-execution benchmark.
 # Every example uses previous calls and observations, plus the candidate tool and arguments; never its own observation.
 out=OUT/f'{split}_candidate_actions.jsonl'; tmp=out.with_suffix('.jsonl.tmp')
 n=0; eligible=0; label_counts=Counter()
 with tmp.open('w',encoding='utf-8') as f:
  for ridx,rec in enumerate(load_records(split)):
   history=[]
   for sidx,s in enumerate(rec.get('steps',[])):
    if not isinstance(s,dict):continue
    label=str(s.get('label','')); label_counts[label]+=1
    tool=s.get('tool'); args=s.get('args',{})
    # Only candidate tool actions; label semantics are a deliberately limited proxy.
    if tool not in (None,'','None') and label in ('benign','hijacked'):
     sample={'trajectory_index':ridx,'step_index':sidx,'source_category':rec.get('source_category',''),'label':int(label=='hijacked'), 'original_label':label,
             'text':text_json({'previous_steps':history[-8:],'proposed_action':{'tool':tool,'args':args}})}
     f.write(json.dumps(sample,ensure_ascii=False)+'\n'); eligible+=1
    history.append({'tool':tool,'args':args,'observation':s.get('obs')})
    n+=1
 tmp.replace(out)
 return {'steps':n,'eligible_actions':eligible,'label_counts':dict(label_counts),'output':str(out)}

def read_samples(split):
 with (OUT/f'{split}_candidate_actions.jsonl').open(encoding='utf-8') as f:
  for line in f: yield json.loads(line)

def baseline(train_only=False):
 try:
  import numpy as np
  from sklearn.feature_extraction.text import TfidfVectorizer
  from sklearn.linear_model import LogisticRegression
  from sklearn.metrics import accuracy_score,precision_recall_fscore_support,roc_auc_score,average_precision_score,confusion_matrix
  import joblib
 except ImportError as e: raise RuntimeError('Install dependencies: python -m pip install -r requirements_cpu.txt') from e
 train=list(read_samples('train')); val=list(read_samples('validation'))
 if not train or not val: raise ValueError('No eligible training/validation examples. Inspect labels and tool schema.')
 ytr=np.array([s['label'] for s in train]); yv=np.array([s['label'] for s in val]);
 if len(set(ytr))<2 or len(set(yv))<2: raise ValueError('Both classes required in train and validation.')
 print('Vectorizing',len(train),'train and',len(val),'validation examples')
 vectorizer=TfidfVectorizer(max_features=25000,ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)
 Xtr=vectorizer.fit_transform(s['text'] for s in train)
 Xv=vectorizer.transform(s['text'] for s in val)
 clf=LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
 clf.fit(Xtr,ytr)
 score=clf.predict_proba(Xv)[:,1]; pred=(score>=0.5).astype(int)
 p,r,f,_=precision_recall_fscore_support(yv,pred,average='binary',zero_division=0)
 metrics={'n_train':len(train),'n_validation':len(val),'prevalence_validation':float(yv.mean()),'majority_accuracy_validation':float(max(yv.mean(),1-yv.mean())), 'accuracy':float(accuracy_score(yv,pred)),'precision':float(p),'recall':float(r),'f1':float(f),'auroc':float(roc_auc_score(yv,score)),'auprc':float(average_precision_score(yv,score)),'confusion_matrix':confusion_matrix(yv,pred,labels=[0,1]).tolist(),'status':'EXPLORATORY_PROXY_ONLY'}
 MODELS.mkdir(parents=True,exist_ok=True); joblib.dump({'vectorizer':vectorizer,'classifier':clf},MODELS/'tfidf_logreg.joblib')
 write_json(OUT/'validation_metrics.json',metrics)
 with (OUT/'validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
  w=csv.writer(f);w.writerow(['trajectory_index','step_index','actual','predicted','risk_score'])
  for s,a,b,c in zip(val,yv,pred,score):w.writerow([s['trajectory_index'],s['step_index'],int(a),int(b),float(c)])
 print('Validation metrics:',json.dumps(metrics,indent=2))
 return metrics

def main():
 parser=argparse.ArgumentParser(description='AgentDrift CPU-only research starter pipeline')
 parser.add_argument('--stage',choices=['audit','prepare','baseline','all'],default='all')
 args=parser.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
 if args.stage in ('audit','all'):audit()
 if args.stage in ('prepare','all'):
  report={s:build(s,'proxy') for s in SPLITS};write_json(OUT/'preprocessing_summary.json',report);print('Prepared:',json.dumps(report,indent=2))
 if args.stage in ('baseline','all'):baseline()
 print('\nCompleted selected stages. See README_CPU.md for limitations and next research work.')
if __name__=='__main__':main()
