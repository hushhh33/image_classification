"""Nested base predictions. Frozen features only. Outer validation labels never enter the inner level."""
import os,json,sys,importlib.util,joblib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
torch.set_num_threads(1)
root=Path(os.environ['ICH_ROOT'])
out=root/('run_'+os.environ['SLURM_JOB_ID'])
def load(name):
    spec=importlib.util.spec_from_file_location(name,Path('..')/name/'fit.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
v2=load('v2');v5=load('v5')
rows=v5.rows;train=v5.train;test=v5.test;y=v5.y
assert v2.rows==rows and len(train)==200 and len(test)==202
def train_heads(a,ev,f,keep):
    def predict(mode,seed,epochs,batch):
        torch.manual_seed(seed)
        if mode in ('R','GRC'):
            raw=features[:,:,v2.modes[mode],:].flatten(2)
            sample=raw[a][valid[a]]
            mu=sample.mean(0);sd=sample.std(0).clamp_min(1e-5)
            inp=(raw-mu)/sd
            model=v2.MIL(inp.shape[-1],mode)
            def forward(idx):return model(inp[idx],valid[idx])
            stats=(mu,sd)
        else:
            raw=vol if mode=='VOL' else roi
            mu=raw[a].mean(0);sd=raw[a].std(0).clamp_min(1e-5)
            inp=((raw-mu)/sd).clamp(-5,5)
            model=v5.Classifier(mode)
            def forward(idx):return model((inp,inp,None,None,None,None),idx)[0]
            stats=(mu,sd)
        opt=torch.optim.AdamW(model.parameters(),lr=.0006 if batch else .001,weight_decay=.03)
        target=torch.tensor([rows[j]['label']=='CVST' for j in a],dtype=torch.float)
        loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.))
        for epoch in range(epochs):
            for j in (torch.randperm(len(a)).split(32) if batch else [torch.arange(len(a))]):
                opt.zero_grad()
                error=loss(forward(a[j.numpy()]),target[j])
                assert torch.isfinite(error)
                error.backward();opt.step()
        model.eval()
        with torch.no_grad():
            pred=forward(ev).sigmoid().numpy()
            if keep:
                path=out/f'{f}_{mode}_{seed}.pt'
                torch.save((model.state_dict(),stats),path)
                model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')[0])
                assert np.allclose(pred,forward(ev).sigmoid().numpy(),rtol=0,atol=1e-6)
        return pred
    dino=np.mean([predict(k,42+f,20,True) for k in ('R','GRC')],axis=0)
    brain=[np.mean([predict(k,s+f,40,False) for s in (2026,3026)],axis=0) for k in ('ROI','VOL')]
    return [dino]+brain
def experts(t,ev,f,keep=False):
    a=train[t]
    assert not np.intersect1d(a,ev).size
    med=np.nanmedian(x[a],axis=0)
    xx=np.where(np.isnan(x),med,x)
    def forest(cls):return cls(n_estimators=300,min_samples_leaf=2,random_state=42+f,n_jobs=1)
    models=[make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=2000)),
            forest(ExtraTreesClassifier),forest(RandomForestClassifier),forest(RandomForestClassifier)]
    preds=[]
    for j,clf in enumerate(models):
        z=xx if j!=3 else xx[:,:e_end]
        clf.fit(z[a],y[t]);preds.append(clf.predict_proba(z[ev])[:,1])
    if keep:joblib.dump((models,med),out/f'trees_{f}.joblib',compress=3)
    return np.column_stack([np.mean(preds[:3],axis=0),preds[3]]+train_heads(a,ev,f,keep))
def outer(f):
    torch.set_num_threads(1)
    a,v=v5.folds[f]
    inner=np.full((len(a),5),np.nan);fold_id=np.full(len(a),-1)
    for j,(t,h) in enumerate(StratifiedKFold(4,shuffle=True,random_state=6026+f).split(a,y[a])):
        assert not np.intersect1d(a[t],v).size and np.all(fold_id[h]==-1)
        inner[h]=experts(a[t],train[a[h]],100+4*f+j)
        fold_id[h]=j
        print('inner',f,j,flush=True)
    assert np.isfinite(inner).all() and min(fold_id)>=0
    pred=experts(a,np.r_[train[v],test],f,True)
    np.savez(out/f'fold_{f}.npz',a=a,v=v,fold_id=fold_id,inner=inner,va=pred[:len(v)],te=pred[len(v):])
    print('outer',f,flush=True)
if __name__=='__main__':
    out.mkdir()
    features,valid,ids=torch.load(root/'dino_112467.pt',weights_only=True,map_location='cpu')
    assert ids==[r['digest'] for r in rows] and len(set(ids))==402
    cache=torch.load(root/'v5/volume_112683.pt',weights_only=True,map_location='cpu')
    assert [r[-1] for r in cache]==ids
    vol=torch.stack([r[0] for r in cache])
    roi=torch.stack([(p[:,0]*a[:,None]).sum(0)/a.sum() for _,_,p,a,_,_ in cache])
    del cache
    extra=np.load(root/'run_112479/extra.npz')
    cols=json.loads((root/'run_112445/linear.json').read_text())['features']
    e_end=len(cols)+extra['e'].shape[1]
    x=np.c_[np.array([[r[k] for k in cols] for r in rows]),extra['e'],extra['b']]
    print('features',x.shape,vol.shape,roi.shape,flush=True)
    with ProcessPoolExecutor(3) as pool:list(pool.map(outer,range(5)))
    print('finished')
