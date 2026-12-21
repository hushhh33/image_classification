import csv,json,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
root=Path(os.environ['ICH_ROOT'])
out=root/('run_'+os.environ['SLURM_JOB_ID'])
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
train,test=[np.array([i for i,r in enumerate(rows) if r['split']==k]) for k in ['Train','Test']]
y=np.array([rows[i]['label']=='CVST' for i in train],int)
folds=list(StratifiedKFold(5,shuffle=True,random_state=2026).split(train,y))
modes=['L','G','F','S','D']
class LowRank(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(3072,4,bias=False),nn.Linear(4,768,bias=False))
        nn.init.zeros_(self[1].weight)
class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        def proj():return nn.Sequential(nn.Dropout(.2),nn.Linear(768,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.25))
        self.local=proj();self.brain=proj()
        self.head=nn.Linear(64 if mode in ('L','G') else 128,1)
        self.adapters=nn.ModuleList([LowRank() for _ in range({'S':1,'D':2}.get(mode,0))])
    def forward(self,idx):
        z=cache['z'][idx]
        if self.adapters:
            h=cache['h'][idx]
            if self.mode=='S':delta=self.adapters[0](h)
            else:delta=torch.cat([self.adapters[0](h[:,:15]),self.adapters[1](h[:,15:])],1)
            z=z+delta*cache['gamma']
        tok=F.layer_norm(z,(768,),cache['scale'],cache['bias'],cache['eps'])
        w=cache['w'][idx].unsqueeze(-1)
        parts=[]
        for j,(sl,layer) in enumerate([(slice(0,15),self.local),(slice(15,21),self.brain)]):
            if (self.mode=='G' and not j) or (self.mode=='L' and j):continue
            a=w[:,sl]
            v=(tok[:,sl]*a).sum(1)/a.sum(1).clamp_min(1.e-6)
            parts.append(layer(F.normalize(v,dim=1)*768**.5))
        return self.head(torch.cat(parts,1)).squeeze(1)

def run(mode):
    torch.set_num_threads(1)
    oof=np.zeros(len(train));pred=[];updates=[]
    for f,(t,v) in enumerate(folds):
        torch.manual_seed(2026+f)
        model=Net(mode)
        opt=torch.optim.AdamW([{'params':list(model.local.parameters())+list(model.brain.parameters())+list(model.head.parameters()),'lr':.0006},
                             {'params':model.adapters.parameters(),'lr':.002}],weight_decay=.03)
        target=torch.tensor(y[t],dtype=torch.float32)
        loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.))
        torch.manual_seed(5000+f)
        for epoch in range(16):
            for j in torch.randperm(len(t)).split(32):
                opt.zero_grad()
                error=loss(model(train[t[j.numpy()]]),target[j])
                error.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
        model.eval()
        with torch.no_grad():
            for module in model.adapters:
                update=float((module[1].weight@module[0].weight).norm())
                assert update>0 and np.isfinite(update)
                updates.append(update)
            oof[v]=model(train[v]).sigmoid().numpy()
            pred.append(model(test).sigmoid().numpy())
            path=out/f'{mode}_{f}.pt'
            torch.save(model.state_dict(),path)
            reload=Net(mode).eval()
            reload.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            assert np.allclose(pred[-1],reload(test).sigmoid().numpy(),rtol=0,atol=1e-6)
    print(mode,'updates',updates,flush=True)
    return mode,(oof,np.mean(pred,axis=0))
def save(name,data):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
def summarise(k,p,y,cv):
    q=p>=.4;tp=int(q[y==1].sum());fp=int(q[y==0].sum())
    return dict(model=k,acc=(q==y).mean(),rec=tp/y.sum(),spec=1-fp/(len(y)-y.sum()),auc=roc_auc_score(y,p),
                tp=tp,fp=fp,sd=np.std([(q[v]==y[v]).mean() for _,v in folds],ddof=1) if cv else '')
def main():
    global cache
    torch.set_num_threads(1)
    cache=torch.load(root/f'views_{sys.argv[1]}.pt',map_location='cpu',weights_only=True)
    assert cache['ids']==[r['digest'] for r in rows]
    out.mkdir()
    with ProcessPoolExecutor(5) as pool:
        probs=dict(pool.map(run,modes))
    (out/'primary.json').write_text(json.dumps(dict(model='EB_D',weight=.3,threshold=.4,source=sys.argv[1])))
    for i,(ix,name) in enumerate([(train,'oof'),(test,'test')]):
        old=list(csv.DictReader((root/'run_112479'/(name+'.csv')).open()))
        assert len(old)==len(ix) and all((r['label'],r['case'])==(rows[j]['label'],rows[j]['case']) for r,j in zip(old,ix))
        d={k:np.array([float(r[k]) for r in old]) for k in ['EB','EB+0.3']}
        for k,p in probs.items():
            d[k]=p[i];d['EB_'+k]=.7*d['EB']+.3*p[i]
        yt=np.array([rows[j]['label']=='CVST' for j in ix],int)
        metrics=[summarise(k,p,yt,i==0) for k,p in d.items()]
        save(name+'_metrics.csv',metrics)
        save(name+'.csv',[dict(label=r['label'],case=r['case'],**{k:float(p[j]) for k,p in d.items()}) for j,r in enumerate(old)])
        print(name,metrics[-1],flush=True)
if __name__=='__main__':main()
