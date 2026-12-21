import csv, json, os, sys, joblib
from pathlib import Path
import torch, numpy as np
from torch import nn
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
root=Path(os.environ.get('ICH_ROOT', str(Path.home() / 'ich_course')))
out=root/('run_'+os.environ['SLURM_JOB_ID'])
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
train=np.array([i for i,r in enumerate(rows) if r['split']=='Train'])
test=np.array([i for i,r in enumerate(rows) if r['split']=='Test'])
y=np.array([rows[i]['label']=='CVST' for i in train],dtype=int)
folds=list(StratifiedKFold(5,shuffle=True,random_state=2026).split(train,y))
modes={'G':[0],'R':[1],'GR':[0,1],'GRC':[0,1,2],'A':[0,1,2],'M':[0,1,2],'W':[0,1,2]}

class MIL(nn.Module):
    def __init__(self,dim,mode):
        super().__init__()
        self.mode=mode
        self.project=nn.Sequential(nn.Dropout(.25),nn.Linear(dim,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.3))
        self.v=nn.Linear(64,32)
        self.u=nn.Linear(64,32)
        self.att=nn.Linear(32,1)
        self.head=nn.Linear(64,1)
    def forward(self,x,valid):
        h=self.project(x)
        a=torch.zeros_like(valid,dtype=h.dtype)
        if self.mode in ('A','M','W'):
            a=self.att(self.v(h).tanh()*self.u(h).sigmoid()).squeeze(-1)
            if self.training and self.mode in ('M','W'):
                top=a.masked_fill(~valid,-torch.inf).argmax(1)
                drop=(torch.rand(len(a))<.3)&(valid.sum(1)>1)
                valid=valid.clone()
                valid[drop,top[drop]]=False
        w=a.masked_fill(~valid,-torch.inf).softmax(1)
        return self.head((h*w.unsqueeze(-1)).sum(1)).squeeze(-1)

def run(mode):
    torch.set_num_threads(1)
    allx=features[:,:,modes[mode],:].flatten(2)
    oof=np.zeros(len(y));pred=[]
    for f,(tr,va) in enumerate(folds):
        torch.manual_seed(2026+f)
        a,b=train[tr],train[va]
        sample=allx[a][valid[a]]
        mu=sample.mean(0);sd=sample.std(0).clamp_min(1e-5)
        x=(allx-mu)/sd
        model=MIL(x.shape[-1],mode)
        opt=torch.optim.AdamW(model.parameters(),lr=.0006,weight_decay=.03)
        loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1. if mode=='W' else 2.))
        labels=torch.tensor(y[tr],dtype=torch.float32)
        for epoch in range(20):
            for j in torch.randperm(len(tr)).split(32):
                idx=a[j.numpy()]
                opt.zero_grad()
                error=loss(model(x[idx],valid[idx]),labels[j])
                error.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            oof[va]=model(x[b],valid[b]).sigmoid().numpy()
            pred.append(model(x[test],valid[test]).sigmoid().numpy())
        torch.save((model.state_dict(),mu,sd),out/f'{mode}_{f}.pt')
    print('trained',mode,flush=True)
    return mode,(oof,np.mean(pred,axis=0))

def stats(y,p,t,auc):
    q=p>=t
    tp=int(q[y==1].sum());fp=int(q[y==0].sum())
    fn=int(y.sum())-tp;tn=len(y)-tp-fp-fn
    return dict(acc=(tp+tn)/len(y),rec=tp/(tp+fn),spec=tn/(tn+fp),auc=auc,
                f1=2*tp/(2*tp+fp+fn),tp=tp,fp=fp,tn=tn,fn=fn)
def save(name,records):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
def rank(r):
    ok=r['rec']>=.86 and r['spec']>=.90
    return ok,r['acc'] if ok else (r['rec']+r['spec'])/2,r['rec'],r['auc']
def main():
    global features,valid
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    features,valid,ids=torch.load(root/f'dino_{sys.argv[1]}.pt',weights_only=True,map_location='cpu')
    assert ids==[r['digest'] for r in rows] and len(set(ids))==402
    with ProcessPoolExecutor(5) as pool:
        probs=dict(pool.map(run,modes))
    lr=joblib.load(root/'run_112445/model.joblib')
    x=np.array([[r[k] for k in lr['features']] for r in rows])
    oof=np.zeros(len(y))
    for tr,va in folds:
        clf=make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=2000))
        oof[va]=clf.fit(x[train[tr]],y[tr]).predict_proba(x[train[va]])[:,1]
    probs['LR']=(oof,lr['model'].predict_proba(x[test])[:,1])
    for k in modes:
        for w in [.25,.5,.75]:
            probs[f'{k}+{w}']=tuple((1-w)*a+w*b for a,b in zip(probs['LR'],probs[k]))
    grid=[];choices=[]
    for k,(p,_) in probs.items():
        auc=roc_auc_score(y,p)
        for i in range(6,27):
            t=i/40
            sd=np.std([np.mean((p[v]>=t)==y[v]) for _,v in folds],ddof=1)
            grid.append(dict(name=k,t=t,sd=sd,**stats(y,p,t,auc)))
        choices.append(max(grid[-21:],key=rank))
    primary=max((r for r in choices if '+' in r['name']),key=rank)
    save('grid.csv',grid)
    save('locked.csv',choices)
    (out/'primary.json').write_text(json.dumps(primary,indent=2))
    print('LOCK',primary,flush=True)
    target=np.array([rows[i]['label']=='CVST' for i in test],dtype=int)
    results=[]
    for r in choices+[r for r in grid if r['t']==.5 and '+' not in r['name']]:
        k=r['name'];p=probs[k][1]
        results.append(dict(name=k,t=r['t'],**stats(target,p,r['t'],roc_auc_score(target,p))))
    save('evaluation.csv',results)
    for j,idx in enumerate([train,test]):
        save(['oof.csv','test.csv'][j],[dict(label=rows[i]['label'],case=rows[i]['case'],
             **{k:float(pair[j][l]) for k,pair in probs.items()}) for l,i in enumerate(idx)])
    print('TEST',next(r for r in results if r['name']==primary['name']))
if __name__=='__main__':main()
