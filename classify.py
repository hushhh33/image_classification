import csv, json, sys, os, itertools, joblib
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, f1_score
from sklearn.svm import SVC
from concurrent.futures import ProcessPoolExecutor

groups=['position','shape','core','context']
def model(kind,seed):
    if kind=='LR': return make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=2000))
    if kind=='SVM': return make_pipeline(StandardScaler(),SVC(C=2,probability=True,random_state=seed))
    cls={'ET':ExtraTreesClassifier,'RF':RandomForestClassifier}[kind]
    return cls(n_estimators=160,min_samples_leaf=2,random_state=seed)

def data(rows,cols):
    return np.array([[r[k] for k in cols] for r in rows]),np.array([int(r['label']=='CVST') for r in rows])

def metrics(y,p,t):
    pred=p>=t
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(acc=accuracy_score(y,pred),ba=balanced_accuracy_score(y,pred),
                sensitivity=tp/(tp+fn),specificity=tn/(tn+fp),f1=f1_score(y,pred),
                auc=roc_auc_score(y,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def cv(args):
    rows,subset,kind=args
    cols=sorted(k for k in rows[0] if k.startswith(tuple(subset)))
    x,y=data(rows,cols)
    splits=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=2026)
    oof=np.zeros((3,len(y)))
    folds=[]
    for i,(tr,va) in enumerate(splits.split(x,y)):
        oof[i//5,va]=model(kind,42+i).fit(x[tr],y[tr]).predict_proba(x[va])[:,1]
        folds.append(va)
    results=[]
    for t in [.30,.35,.40,.45,.50,.55,.60]:
        scores=np.array([np.mean((oof[i//5,idx]>=t)==y[idx]) for i,idx in enumerate(folds)])
        sd=scores.std(ddof=1)
        m=metrics(np.tile(y,3),oof.ravel(),t)
        results.append(dict(groups='+'.join(subset),model=kind,threshold=t,n=len(cols),
                            sd=sd,score=m['acc']-.25*sd,**m))
    return results,oof,cols

def save(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def rank(r):return r['score'],r['ba'],r['auc'],-r['n']

def main(root,out):
    rows=[json.loads(line) for line in (root/'features.jsonl').read_text().splitlines()]
    train,test=([r for r in rows if r['split']==s] for s in ['Train','Test'])
    assert len(train)==200 and len(test)==202 and len(set(r['digest'] for r in rows))==402
    out.mkdir(parents=True,exist_ok=False)
    subsets=[s for i in range(1,5) for s in itertools.combinations(groups,i)]
    tasks=[(train,s,k) for s in subsets for k in ['LR','ET','RF','SVM']]
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK',4))) as pool:
        res=list(pool.map(cv,tasks))
    grid=[r for rs,_,_ in res for r in rs]
    save(out/'grid.csv',sorted(grid,key=rank,reverse=True))
    best=max(grid,key=rank)
    save(out/'ablation.csv',[r for r in grid if r['model']==best['model'] and r['threshold']==best['threshold']])
    save(out/'comparison.csv',[max((r for r in grid if r['model']==k),key=rank) for k in ['LR','ET','RF','SVM']])
    _,oof,cols=next(t for t in res if best in t[0])
    print('Locked',best,flush=True)
    x,y=data(train,cols)
    save(out/'oof.csv',[dict(case=r['case'],label=r['label'],p1=p[0],p2=p[1],p3=p[2]) for r,p in zip(train,oof.T)])
    clf=model(best['model'],42).fit(x,y)
    joblib.dump(dict(model=clf,features=cols,config=best),out/'model.joblib')
    xt,yt=data(test,cols)
    p=clf.predict_proba(xt)[:,1]
    t=best['threshold']
    save(out/'test.csv',[dict(case=r['case'],label=r['label'],p_cvst=v,pred='CVST' if v>=t else 'PICH') for r,v in zip(test,p)])
    result=dict(selected=best,test=metrics(yt,p,t),majority=float(np.mean(yt==0)))
    print(result)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
