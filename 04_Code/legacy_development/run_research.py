"""CPU research runner. Usage: python run_research.py --mode smoke|baseline|all"""
import argparse
import json
from pathlib import Path
import numpy as np

from research_pipeline.core import load_actions, metrics, save_json

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'/'agentdrift'/'repository'/'data_taskdisjoint'
RESULTS=ROOT/'results'/'csce883_research'
MODELS=ROOT/'models'/'csce883_research'

def baseline(max_train=None,max_val=None):
    import joblib
    from sklearn.pipeline import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    train=load_actions(DATA/'train.jsonl',max_train)
    val=load_actions(DATA/'val.jsonl',max_val)
    if not train or not val:
        raise ValueError('No eligible actions found')
    y_train=np.array([r['label'] for r in train]); y_val=np.array([r['label'] for r in val])
    if len(set(y_train))<2 or len(set(y_val))<2:
        raise ValueError('Both classes must occur in train and validation; increase --max-trajectories')
    pipe=Pipeline([('tfidf',TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=1,sublinear_tf=True)),
                   ('lr',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42))])
    pipe.fit([r['text'] for r in train],y_train)
    scores=pipe.predict_proba([r['text'] for r in val])[:,1]
    report=metrics(y_val,scores)
    report.update({'status':'EXPLORATORY_PROXY_ONLY','train_actions':len(train),
                   'validation_actions':len(val),'user_request_available':False,
                   'limitations':['User request not established in source schema',
                     'Outcome-dependent step labels not fully validated',
                     'No cross-benchmark evaluation or PA-HSG training',
                     'Binary proxy excludes injection_point and failed_injection']})
    RESULTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    save_json(RESULTS/'baseline_metrics.json',report)
    joblib.dump(pipe,MODELS/'baseline.joblib')
    import csv
    with (RESULTS/'baseline_validation_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['trajectory','step','label','score'])
        for r,s in zip(val,scores):w.writerow([r['trajectory'],r['step'],r['label'],float(s)])
    print(json.dumps(report,indent=2))

def audit():
    counts={}
    for split,filename in [('train','train.jsonl'),('validation','val.jsonl'),('test','test.jsonl')]:
        p=DATA/filename
        if not p.exists():
            raise FileNotFoundError(f'{p} missing. Copy package into CSCE883_Final_Project root.')
        from research_pipeline.core import read_jsonl
        from collections import Counter
        labels=Counter();n=0;steps=0
        for rec in read_jsonl(p):
            n+=1
            for s in rec.get('steps',[]):
                steps+=1;labels[str(s.get('label'))]+=1
        counts[split]={'trajectories':n,'steps':steps,'labels':dict(labels)}
    save_json(RESULTS/'dataset_audit.json',counts)
    print(json.dumps(counts,indent=2))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['audit','smoke','baseline','all'],default='smoke')
    parser.add_argument('--max-trajectories',type=int,default=300,
                        help='Cap train and validation trajectories in baseline; 0 means full splits')
    args=parser.parse_args()
    if args.mode in ('audit','all'):audit()
    if args.mode in ('smoke','all'):
        from research_pipeline.model import smoke_test
        result=smoke_test();save_json(RESULTS/'hierarchical_smoke.json',result)
        print('Hierarchical smoke test PASSED:',result)
    if args.mode in ('baseline','all'):
        limit=args.max_trajectories or None
        baseline(limit,limit)
    print('Finished. See README.md for scientific limitations.')

if __name__=='__main__':main()
