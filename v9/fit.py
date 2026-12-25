import os,sys,json,joblib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
from prepare import read_rows
from network import Joint
modes=['L','M','G','V','A','AV','AF']
def init(root,source,dest):
    global out,X,y,vol,group,names,views,prior
    torch.set_num_threads(1)
    out=dest
    data=read_rows(root);rows=[r[0] for r in data]
    y=np.array([r['label']=='CVST' for r in rows],int)
    vol=np.array([r['shape_ml'] for r in rows])
    group=2*y+(vol>21.73).astype(int)
    names=[k for k in rows[0] if k.startswith(('shape','core','context','position'))]
    X=np.array([[[r[k] for k in names] for r in case[:3]] for case in data])
    assert X.shape==(200,3,63) and y.sum()==50
    with np.load(source/'volumes.npz') as d:
        assert list(d['ids'])==[r['digest'] for r in rows]
        views=torch.from_numpy(d['x']);prior=torch.from_numpy(d['p'])
    assert views.shape==(200,3,2,8,24,24) and prior.shape==(200,2,8,12)
def save(name,x):
    (out/(name+'.json')).write_text(json.dumps(x,default=lambda v:v.tolist(),allow_nan=False))
def deep(mode,a,b,seed,tag):
    torch.manual_seed(seed)
    model=Joint(mode)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    t=torch.tensor(y[a],dtype=torch.float32)
    weights=(1+t)*torch.tensor(np.where(np.isin(group[a],[0,3]),1.5,1.),dtype=torch.float32)
    x=views[a];p=prior[a]
    for step in range(20):
        opt.zero_grad(set_to_none=True)
        loss=F.binary_cross_entropy_with_logits(model(x,p),t,weight=weights)
        loss.backward()
        if step==0 and mode=='AV':
            assert all(m.weight.grad.norm()>0 for m in [model.local.layers[0],model.brain.layers[0],model.region,model.att.out_proj])
        opt.step()
    with torch.no_grad():
        model.eval()
        prob=model(views[b],prior[b]).sigmoid()
        assert prob.isfinite().all()
        if 'inner' not in tag:
            path=out/(tag+'_'+mode+'.pt')
            torch.save(model.state_dict(),path)
            test_model=Joint(mode).eval()
            test_model.load_state_dict(torch.load(path,weights_only=True))
            assert torch.allclose(prob,test_model(views[b],prior[b]).sigmoid(),atol=1e-6)
    return prob.numpy()

def fit(a,b,seed,tag):
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.02,max_iter=2000))
    clf.fit(X[a].reshape(-1,63),np.repeat(y[a],3))
    if 'inner' not in tag:joblib.dump((names,clf),out/(tag+'.joblib'))
    probs={'LR':clf.predict_proba(X[b,0])[:,1]}
    for mode in modes:
        probs[mode]=deep(mode,a,b,seed,tag)
    return probs
def splits(u,n):
    for a,b in StratifiedKFold(n,shuffle=True,random_state=2026).split(u,y[u]):
        yield u[a],u[b]
def combos(p):
    q={'LR':p['LR']}
    for k in modes:
        q[k]=p[k]
        for wgt in [.25,.5]:q[k+str(wgt)]=wgt*p[k]+(1-wgt)*p['LR']
    return q
def choose(u,tag):
    p={k:np.zeros(200) for k in ['LR']+modes}
    folds=[]
    for j,(a,b) in enumerate(splits(u,4)):
        folds.append(b)
        for k,v in fit(a,b,2026+j,tag+'inner'+str(j)).items():p[k][b]=v
    assert np.array_equal(np.sort(np.concatenate(folds)),np.sort(u))
    q=combos({k:v[u] for k,v in p.items()})
    grid=[];best={}
    for k,v in q.items():
        for t in np.arange(8,25)/40:
            ok=(v>=t)==y[u]
            rates=[ok[group[u]==g].mean() for g in range(4)]
            ba=np.mean([ok[y[u]==g].mean() for g in [0,1]])
            score=np.round([.5*(ba+min(rates[0],rates[3])),min(rates),ok.mean(),-abs(t-.5)],12).tolist()
            grid.append(dict(name=k,t=t,r=rates,score=score))
        best[k]=max(grid[-17:],key=lambda g:g['score'])
    best['selected']=max(grid,key=lambda g:g['score'])
    save(tag,dict(u=u,folds=folds,p={k:v[u] for k,v in p.items()},grid=grid,best=best))
    print(tag,best['selected'],flush=True)
    return best
def task(j):
    u=np.arange(200)
    if j==5:
        choose(u,'final')
        fit(u,u,2026,'final')
        return None
    a,b=list(splits(u,5))[j]
    tag='outer'+str(j)
    best=choose(a,tag)
    q=combos(fit(a,b,2026,tag))
    return b,best,q
def run(root,source,dest,workers=6):
    dest.mkdir()
    init(root,source,dest)
    P={};T={};fold=np.full(200,-1)
    with ProcessPoolExecutor(workers,initializer=init,initargs=(root,source,dest)) as pool:
        for j,result in enumerate(pool.map(task,range(6))):
            if result is None:continue
            b,best,q=result
            fold[b]=j
            for k,g in best.items():
                P.setdefault(k,np.zeros(200))[b]=q[g['name']]
                T.setdefault(k,np.zeros(200))[b]=g['t']
    assert (fold>=0).all()
    save('oof',dict(y=y,vol=vol,group=group,p=P,t=T,fold=fold))
    report={}
    for k,p in P.items():
        ok=(p>=T[k])==y
        report[k]=dict(acc=ok.mean(),sd=np.std([ok[fold==i].mean() for i in range(5)],ddof=1),
          rec=ok[y==1].mean(),spec=ok[y==0].mean(),auc=roc_auc_score(y,p),
          correct=[ok[group==i].sum() for i in range(4)])
    save('metrics',report);print('finished',report['selected'])
if __name__=='__main__':
    root=Path(os.environ['ICH_ROOT'])
    run(root,root/('run_'+sys.argv[1]),root/('run_'+os.environ['SLURM_JOB_ID']))
