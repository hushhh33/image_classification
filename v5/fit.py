"""V5: train only on Train. All case labels are excluded from feature tensors."""
import os,sys,json,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch,numpy as np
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
modes=['VOL','ROI','X','AX','AX_SC','AX_HC','X_HC']
def pack(cache):
    assert [v[-1] for v in cache]==[r['digest'] for r in rows] and len(cache)==402
    g=torch.stack([r[0] for r in cache])
    q=torch.stack([(p[:,0]*a[:,None]).sum(0)/a.sum() for _,_,p,a,_,_ in cache])
    h=torch.zeros(402,32,512);b=torch.zeros(402,32,3,768)
    valid=torch.zeros(402,32,4,dtype=torch.bool);pos=torch.zeros(402,32,2)
    for i,(_,l,p,a,m,_) in enumerate(cache):
        n=len(a); assert 1<=n<=32 and a.sum()>0
        h[i,:n]=l;b[i,:n]=p[:,1:]
        valid[i,:n,0]=True;valid[i,:n,1:]=m[:,1:]
        z=torch.linspace(0,1,n);rel=z-(z*a).sum()/a.sum()
        pos[i,:n]=torch.stack([rel,rel.abs()],1)
    print('valid tokens',valid.sum((0,1)),flush=True)
    return g,q,h,b,valid,pos

def fold_inputs(idx,mode):
    g,q,h,b,mask,pos=packed
    features=[];stats=[]
    # Means and scales are fitted on training cases or their valid tokens only.
    for k,v in enumerate((g,q,h,b)):
        if (mode=='ROI' and k!=1) or (mode=='VOL' and k!=0) or (k==3 and not mode.startswith('AX')):
            features.append(None);stats.append(None);continue
        vv=v[idx]
        if k==2:vv=vv[mask[idx,:,0]]
        if k==3:vv=vv[mask[idx,:,1:]]
        mu=vv.mean(0);sd=vv.std(0).clamp_min(1e-5)
        stats.append((mu,sd));features.append(((v-mu)/sd).clamp(-5,5))
    return (*features,mask,pos),stats

def proj(dim):return nn.Sequential(nn.Linear(dim,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.25))
class Classifier(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.g=proj(512);self.q=proj(768)
        self.h=proj(512);self.b=proj(768)
        self.depth=nn.Linear(2,64)
        self.types=nn.Parameter(torch.randn(4,64)*.02)
        self.att=nn.MultiheadAttention(64,4,batch_first=True,dropout=.1)
        self.merge=proj(192)
        self.head=nn.Linear(64,1)
    def forward(self,inputs,idx):
        g,q,h,b,mask,pos=inputs
        if self.mode=='VOL':z=self.g(g[idx])
        elif self.mode=='ROI':z=self.q(q[idx])
        else:
            query=self.q(q[idx])
            keys=self.h(h[idx]).unsqueeze(2)
            if self.mode.startswith('AX'):
                keys=torch.cat((keys,self.b(b[idx])),2)
            n=keys.size(2)
            keys=(keys+self.types[:n]+self.depth(pos[idx])[:,:,None]).flatten(1,2)
            pad=~mask[idx,:,:n].flatten(1,2)
            att,_=self.att(query[:,None],keys,keys,key_padding_mask=pad,need_weights=False)
            z=self.merge(torch.cat([self.g(g[idx]),query,att[:,0]],1))
        return self.head(z).squeeze(1),z

def pairs(idx,target):
    a=torch.tensor([[np.log1p(rows[i]['shape_ml']),rows[i]['shape_fill'],rows[i]['core_median'],
                     rows[i]['shape_components'],rows[i]['position_bonemedian']] for i in idx],dtype=torch.float)
    a=(a-a.mean(0))/a.std(0).clamp_min(1e-6)
    same=target[:,None]==target[None,:]
    nearest=torch.cdist(a,a).masked_fill(same,torch.inf).topk(5,largest=False).indices
    assert not same.gather(1,nearest).any()
    hard=torch.zeros_like(same).scatter_(1,nearest,True)
    return same.fill_diagonal_(False),hard

def contrast(z,pos,hard):
    z=F.normalize(z,dim=1)
    sim=z@z.T/.15
    den=sim+hard.float()*np.log(4.)
    den=den.masked_fill(torch.eye(len(z),dtype=torch.bool),-torch.inf)
    return (den.logsumexp(1)-(pos*sim).sum(1)/pos.sum(1)).mean()

def run(mode):
    torch.set_num_threads(1)
    oof=np.zeros(len(train));pred=[]
    for f,(a,v) in enumerate(folds):
        idx=train[a];target=torch.tensor(y[a],dtype=torch.float)
        inp,stats=fold_inputs(idx,mode)
        pos,hard=pairs(idx,target)
        for base in [2026,3026]:
            torch.manual_seed(base+f)
            model=Classifier(mode)
            opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.03)
            for _ in range(40):
                opt.zero_grad()
                logits,z=model(inp,idx)
                loss=F.binary_cross_entropy_with_logits(logits,target,pos_weight=torch.tensor(2.))
                if mode.endswith(('_HC','_SC')):
                    loss=loss+.15*contrast(z,pos,hard if mode.endswith('_HC') else torch.zeros_like(hard))
                assert torch.isfinite(loss)
                loss.backward();opt.step()
            path=out/f'{mode}_{f}_{base}.pt'
            torch.save((model.state_dict(),stats),path)
            model.eval()
            with torch.no_grad():
                va=model(inp,train[v])[0].sigmoid()
                p=model(inp,test)[0].sigmoid()
                state,_=torch.load(path,map_location='cpu',weights_only=True)
                replay=Classifier(mode).eval();replay.load_state_dict(state)
                assert torch.allclose(p,replay(inp,test)[0].sigmoid(),atol=1e-6,rtol=0)
                oof[v]+=va.numpy()/2;pred.append(p.numpy())
        print(mode,f,flush=True)
    return mode,(oof,np.mean(pred,axis=0))
def save(name,data):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def main():
    global packed
    torch.set_num_threads(1)
    packed=pack(torch.load(root/'v5'/f'volume_{sys.argv[1]}.pt',map_location='cpu',weights_only=True))
    out.mkdir()
    (out/'primary.json').write_text(json.dumps(dict(name='EB_AX_HC',weight=.3,threshold=.4,source=sys.argv[1])))
    with ProcessPoolExecutor(5) as pool:probs=dict(pool.map(run,modes))
    for j,(ix,name) in enumerate([(train,'oof'),(test,'test')]):
        prev=list(csv.DictReader((root/'run_112479'/(name+'.csv')).open()))
        assert len(prev)==len(ix) and all((r['label'],r['case'])==(rows[i]['label'],rows[i]['case']) for r,i in zip(prev,ix))
        d={k:np.array([float(r[k]) for r in prev]) for k in ('EB','EB+0.3')}
        for k,t in probs.items():
            d[k]=t[j];d['EB_'+k]=.7*d['EB']+.3*t[j]
        labels=np.array([rows[i]['label']=='CVST' for i in ix])
        metrics=[]
        for k,p in d.items():
            q=p>=.4
            sd=np.std([(q[v]==labels[v]).mean() for _,v in folds],ddof=1) if not j else ''
            metrics.append(dict(model=k,acc=(q==labels).mean(),rec=q[labels].mean(),spec=1-q[~labels].mean(),
                                auc=roc_auc_score(labels,p),tp=q[labels].sum(),fp=q[~labels].sum(),sd=sd))
        save(name+'_metrics.csv',metrics)
        save(name+'.csv',[dict(label=r['label'],case=r['case'],**{k:float(p[i]) for k,p in d.items()}) for i,r in enumerate(prev)])
        print(name,next(r for r in metrics if r['model']=='EB_AX_HC'),flush=True)
if __name__=='__main__':main()
