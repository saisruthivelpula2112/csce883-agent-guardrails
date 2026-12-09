"""CSCE883 publication-oriented CPU pipeline. Exploratory until protocol reviewed.
Requires AgentDrift data_taskdisjoint/{train,val,test}.jsonl.
No external benchmark or PA-HSG training is silently claimed.
"""
import argparse, csv, hashlib, json, random, sys, time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data' / 'agentdrift' / 'repository' / 'data_taskdisjoint'
OUT = ROOT / 'results' / 'december_research'
MODELS = ROOT / 'models' / 'december_research'
LABELS = {'benign':0, 'hijacked':1}
SPLITS = {'train':'train.jsonl','validation':'val.jsonl','test':'test.jsonl'}

def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')

def iter_records(split):
    path = RAW / SPLITS[split]
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}. Run from the project root and ensure the dataset is present.')
    with path.open(encoding='utf-8') as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)

def audit():
    report = {}
    task_ids = {}
    for split in SPLITS:
        counts, n, steps, missing_task = Counter(), 0, 0, 0
        ids = set()
        for i, r in iter_records(split):
            n += 1
            task = r.get('task')
            if not isinstance(task,str) or not task.strip(): missing_task += 1
            # Task hashes diagnose duplicate task strings, not guaranteed task identity.
            if isinstance(task,str): ids.add(hashlib.sha256(task.strip().encode()).hexdigest())
            for s in r.get('steps',[]):
                if isinstance(s,dict):
                    steps += 1
                    counts[str(s.get('label'))] += 1
        report[split] = {'trajectories':n,'steps':steps,'labels':dict(counts),'missing_task':missing_task}
        task_ids[split] = ids
    report['identical_task_text_overlap'] = {f'{a}_{b}':len(task_ids[a]&task_ids[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    report['warnings'] = ['Identical task-text overlap is not a complete task-disjointness audit.', 'Review dataset documentation and label semantics before scientific claims.', 'Original task is treated as trusted user request; verify this assumption.']
    dump(OUT/'audit.json',report)
    print('Audit:',json.dumps(report,indent=2))
    return report

def collect(split, limit=0, history_size=3, include_provenance=True, seed=42):
    rows = []
    for traj_i,r in iter_records(split):
        task = r.get('task')
        if not isinstance(task,str) or not task.strip(): continue
        history = []
        for j,s in enumerate(r.get('steps',[])):
            if not isinstance(s,dict): continue
            tool = s.get('tool')
            label = str(s.get('label','')).strip().lower()
            if tool and label in LABELS:
                action = json.dumps({'tool':tool,'args':s.get('args',{})},ensure_ascii=False,default=str)
                if include_provenance:
                    pieces = ['[TRUSTED_USER_TASK] '+task] + ['[UNTRUSTED_TOOL_OBSERVATION] '+h for h in history[-history_size:]] + ['[PROPOSED_AGENT_ACTION] '+action]
                else:
                    pieces = [task] + history[-history_size:] + [action]
                rows.append({'text':'\n'.join(pieces),'y':LABELS[label],'trajectory_index':traj_i,'step_index':j,'label':label})
            # Never include current observation in its own candidate input.
            if tool:
                history.append(json.dumps({'tool':tool,'observation':s.get('obs')},ensure_ascii=False,default=str))
    if limit>0:
        rng=random.Random(seed)
        # Trajectory-based sampling avoids selecting only early trajectories.
        groups={}
        for row in rows: groups.setdefault(row['trajectory_index'],[]).append(row)
        keys=list(groups);rng.shuffle(keys)
        chosen=[]
        for k in keys:
            chosen.extend(groups[k])
            if len(chosen)>=limit: break
        rows=chosen[:limit]
    return rows

def measure(y, score, threshold=0.5):
    y=np.asarray(y,dtype=int); score=np.asarray(score,dtype=float)
    pred=(score>=threshold).astype(int)
    p,r,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    result={'n':len(y),'positive_count':int(y.sum()),'positive_rate':float(y.mean()),'accuracy':float(accuracy_score(y,pred)),'precision':float(p),'recall':float(r),'f1':float(f),'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist(),'brier':float(brier_score_loss(y,score))}
    result['auroc']=float(roc_auc_score(y,score)) if len(set(y))==2 else None
    result['auprc']=float(average_precision_score(y,score)) if len(set(y))==2 else None
    return result

def risk_curve(y,score):
    # REVIEW band: score between low and high. Automatic decisions outside band.
    y=np.asarray(y,dtype=int); score=np.asarray(score,dtype=float)
    output=[]
    for low,high in [(0.1,0.9),(0.2,0.8),(0.3,0.7),(0.4,0.6),(0.45,0.55)]:
        allow=score<=low; block=score>=high; automatic=allow|block
        positives=(y==1).sum(); negatives=(y==0).sum()
        output.append({'allow_threshold':low,'block_threshold':high,'coverage':float(automatic.mean()),'review_rate':float((~automatic).mean()),'unsafe_allow_rate':float(((y==1)&allow).sum()/positives) if positives else None,'false_block_rate':float(((y==0)&block).sum()/negatives) if negatives else None})
    return output

def save_rows(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def bootstrap_ci(y,score,seed=42,reps=300):
    # Cluster bootstrap by trajectory is preferred; this is row bootstrap and marked exploratory.
    rng=np.random.default_rng(seed); y=np.asarray(y);score=np.asarray(score);vals=[]
    for _ in range(reps):
        idx=rng.integers(0,len(y),len(y)); vals.append(measure(y[idx],score[idx])['f1'])
    return [float(x) for x in np.quantile(vals,[.025,.975])]

def run_baselines(limit=0, final_test=False, max_features=30000):
    train=collect('train',limit); val=collect('validation',limit)
    for name,rows in [('train',train),('validation',val)]:
        if len(rows)<2 or len(set(r['y'] for r in rows))<2:
            raise RuntimeError(f'{name}: insufficient samples or missing class; increase --limit')
    xtr=[r['text'] for r in train]; ytr=np.array([r['y'] for r in train]);xv=[r['text'] for r in val];yv=np.array([r['y'] for r in val])
    print('Eligible samples:',len(train),len(val), 'class counts:',dict(Counter(ytr)),dict(Counter(yv)),flush=True)
    configurations=[('logistic_regression',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)),('linear_svm',LinearSVC(class_weight='balanced',random_state=42))]
    all_metrics={}
    for name,clf in configurations:
        print('Training',name,flush=True)
        pipe=Pipeline([('tfidf',TfidfVectorizer(max_features=max_features,ngram_range=(1,2),min_df=2,sublinear_tf=True)),('classifier',clf)])
        pipe.fit(xtr,ytr)
        if name=='linear_svm':
            # SVM margins are not calibrated probabilities; sigmoid mapping here is only a proxy.
            margin=pipe.decision_function(xv); scores=1/(1+np.exp(-np.clip(margin,-30,30)))
            calibrated=False
        else:
            scores=pipe.predict_proba(xv)[:,1];calibrated=False
        metrics=measure(yv,scores)
        metrics.update({'train_samples':len(train),'validation_samples':len(val),'probability_calibrated':calibrated,'status':'EXPLORATORY_BINARY_PROXY','label_policy':'benign vs hijacked only; injection_point and failed_injection excluded'})
        metrics['row_bootstrap_f1_95ci_exploratory']=bootstrap_ci(yv,scores)
        metrics['risk_curve']=risk_curve(yv,scores)
        all_metrics[name]=metrics
        MODELS.mkdir(parents=True,exist_ok=True);joblib.dump(pipe,MODELS/f'{name}.joblib')
        save_rows(OUT/f'{name}_validation_predictions.csv',[{'trajectory_index':r['trajectory_index'],'step_index':r['step_index'],'label':r['label'],'y':r['y'],'score':float(s)} for r,s in zip(val,scores)])
        save_rows(OUT/f'{name}_risk_curve.csv',metrics['risk_curve'])
        print(name,'validation F1:',round(metrics['f1'],4),'AUPRC:',metrics['auprc'],flush=True)
    dump(OUT/'baseline_metrics.json',all_metrics)
    if final_test:
        print('Final test explicitly enabled. Do not tune after inspecting these results.',flush=True)
        test=collect('test',0)
        xt=[r['text'] for r in test]; yt=np.array([r['y'] for r in test])
        test_metrics={}
        for name,_ in configurations:
            pipe=joblib.load(MODELS/f'{name}.joblib')
            if name=='linear_svm':
                margin=pipe.decision_function(xt);score=1/(1+np.exp(-np.clip(margin,-30,30)))
            else: score=pipe.predict_proba(xt)[:,1]
            test_metrics[name]=measure(yt,score)
            save_rows(OUT/f'{name}_test_predictions.csv',[{'trajectory_index':r['trajectory_index'],'step_index':r['step_index'],'label':r['label'],'y':r['y'],'score':float(s)} for r,s in zip(test,score)])
        dump(OUT/'LOCKED_TEST_METRICS.json',test_metrics)
    return all_metrics

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics_path=OUT/'baseline_metrics.json'
    if not metrics_path.exists(): raise FileNotFoundError('Run baselines first')
    m=json.loads(metrics_path.read_text(encoding='utf-8'))
    for name,rec in m.items():
        curve=rec['risk_curve']; x=[r['coverage'] for r in curve];y=[r['unsafe_allow_rate'] for r in curve]
        plt.figure(figsize=(6.5,4));plt.plot(x,y,marker='o');plt.xlabel('Automatic decision coverage');plt.ylabel('Unsafe-allow rate (reference hijacked)');plt.title(f'{name}: exploratory risk–coverage');plt.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/f'{name}_risk_coverage.png',dpi=180);plt.close()
    print('Figures saved to',OUT)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['audit','baselines','plots','all'],default='all')
    p.add_argument('--limit',type=int,default=1000,help='Max eligible steps per split; 0 = all')
    p.add_argument('--final-test',action='store_true',help='Explicitly unlock held-out test; only after protocol is frozen')
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    print('CSCE883 CPU research pipeline | stage:',a.stage,flush=True)
    if a.stage in ('audit','all'): audit()
    if a.stage in ('baselines','all'):run_baselines(a.limit,a.final_test)
    if a.stage in ('plots','all'):plot()
    dump(OUT/'PROTOCOL_WARNINGS.json',{'status':'EXPLORATORY_NOT_PUBLICATION_READY','warnings':['Review AgentDrift label definitions before treating benign/hijacked as pre-execution ground truth.','Current features use task and preceding observations, but role provenance is inferred from schema, not independently verified.','Current baselines exclude injection_point and failed_injection; report excluded counts.','SVM sigmoid score is not calibrated. Risk curves are descriptive, not guaranteed risk control.','Bootstrap confidence intervals resample steps, not trajectories; replace with trajectory-cluster bootstrap for paper.','No PA-HSG evaluation, external transfer, or conformal guarantee is implemented in this package.','Do not tune using held-out test.']})
    print('FINISHED. Results:',OUT,flush=True)

if __name__=='__main__': main()
