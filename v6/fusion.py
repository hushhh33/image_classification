"""Calibrated mixture of experts. The outcome of Test is read only after threshold lock."""
import csv,json,os,sys,itertools
from pathlib import Path
import numpy as np, torch
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,log_loss
from torch.nn import functional as F
torch.set_num_threads(1)
root=Path(os.environ['ICH_ROOT'])
base=root/('run_'+sys.argv[1])
out=root/('run_'+os.environ['SLURM_JOB_ID'])
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
train,test=([r for r in rows if r['split']==s] for s in ('Train','Test'))
y=np.array([r['label']=='CVST' for r in train],int)
def context(rr):
    return np.array([[np.log1p(r['shape_ml']),r['shape_fill'],r['core_median'],r['shape_components'],r['position_bonemedian']] for r in rr])
def lg(x):return logit(x.clip(.001,.999))
def save(name,data):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def read(id_,name,rr):
    data=list(csv.DictReader((root/f'run_{id_}'/f'{name}.csv').open()))
    assert len(data)==len(rr) and all((r['label'],r['case'])==(s['label'],s['case']) for r,s in zip(data,rr))
    return data
names=['EB','E_RF','DINO','ROI','VOL']
prior=np.array([.4,.2,.25,.1,.05])
configs=['plain','D','C','R','DC','DR','CR','DCR','uniform','two','noBrain','noERF','fixed','fixedCal','original']
def fixed(p):return .7*p[:,0]+.3*p[:,2]
def design(p,m,di):
    return np.c_[m,p,p.std(1),abs(p[:,0]-p[:,di])]
def fit(k,p,m,target):
    if k in ('fixed','original'):return {}
    mask={'two':[0,2],'noBrain':[0,1,2],'noERF':[0,2,3,4]}.get(k,list(range(5)))
    if k=='fixedCal':
        reg=LogisticRegression(C=1.).fit(lg(fixed(p))[:,None],target)
        return dict(a=float(reg.coef_[0,0]),b=float(reg.intercept_[0]))
    code=k if k in configs[:8] else 'DCR'
    x=p[:,mask]
    a=np.ones(len(mask));b=np.zeros(len(mask))
    if 'C' in code:
        for i in range(len(mask)):
            clf=LogisticRegression(C=1).fit(lg(x[:,i])[:,None],target)
            a[i]=clf.coef_[0,0];b[i]=clf.intercept_[0]
    logits=torch.tensor(lg(x)*a+b)
    z=design(x,m,mask.index(2))
    mu=z.mean(0);sd=z.std(0).clip(.001)
    z=torch.tensor(((z-mu)/sd).clip(-3,3))
    pi=torch.tensor(np.log(prior[mask]/prior[mask].sum()))
    theta=torch.zeros((z.shape[1],len(mask)),dtype=torch.double,requires_grad=True)
    shift=torch.zeros_like(pi,requires_grad=True)
    bias=torch.zeros((),dtype=torch.double,requires_grad=True)
    labels=torch.tensor(target,dtype=torch.double)
    pos,neg=np.where(target==1)[0],np.where(target==0)[0]
    dist=torch.cdist(z[pos,:5],z[neg,:5])
    score=fixed(p)
    gap=torch.tensor(score[pos,None]-score[None,neg])
    pairs=torch.zeros_like(dist,dtype=torch.bool)
    for matrix in (gap,dist):pairs.scatter_(1,matrix.topk(5,largest=False).indices,True)
    if k=='uniform':pairs[:]=True
    opt=torch.optim.Adam([theta,shift,bias],lr=.02)
    for _ in range(120):
        opt.zero_grad()
        weights=(pi+shift+(z@theta if 'D' in code else 0.)).softmax(-1)
        s=(logits*weights).sum(1)+bias
        loss=F.binary_cross_entropy_with_logits(s,labels)+.035*theta.square().sum()+.025*shift.square().sum()+.01*bias.square()
        if 'R' in code:loss=loss+.20*F.softplus(s[neg][None,:]-s[pos][:,None])[pairs].mean()
        assert torch.isfinite(loss)
        loss.backward();opt.step()
    return dict(mask=mask,a=a.tolist(),b=b.tolist(),mu=mu.tolist(),sd=sd.tolist(),
                bias=float(bias.detach()),theta=theta.detach().tolist(),offset=(pi+shift).detach().tolist())
def infer(k,state,p,m):
    if k in ('fixed','original'):return fixed(p),None
    if k=='fixedCal':return expit(lg(fixed(p))*state['a']+state['b']),None
    x=p[:,state['mask']]
    z=((design(x,m,state['mask'].index(2))-state['mu'])/state['sd']).clip(-3,3)
    w=z@np.array(state['theta'])+state['offset']
    w=np.exp(w-w.max(axis=1,keepdims=True));w/=w.sum(1,keepdims=True)
    return expit(((lg(x)*state['a']+state['b'])*w).sum(1)+state['bias']),w
def metric(k,p,t,truth,fid=None):
    pred=p>=t
    tp=int(pred[truth==1].sum());fp=int(pred[truth==0].sum())
    sd=np.std([np.mean(pred[fid==i]==truth[fid==i]) for i in range(5)],ddof=1) if fid is not None else ''
    return dict(model=k,t=t,acc=np.mean(pred==truth),rec=tp/int(truth.sum()),spec=1-fp/int((truth==0).sum()),
        tp=tp,fp=fp,auc=roc_auc_score(truth,p),brier=np.mean((truth-p)**2),nll=log_loss(truth,p),sd=sd)
def rank(r):
    ok=r['rec']>=.88 and r['spec']>=.92
    return ok,r['acc'] if ok else (r['rec']+r['spec'])/2,r['rec'],-abs(r['t']-.40)
def main():
    out.mkdir()
    m=context(train);mt=context(test)
    oof={k:np.zeros(len(y)) for k in configs}
    wt=np.zeros((200,5));p=np.zeros_like(wt);pt=[];fid=np.full(len(y),-1)
    for f in range(5):
        cache=np.load(base/f'fold_{f}.npz')
        a,v=cache['a'],cache['v']
        assert len(set(a)&set(v))==0 and len(set(a)|set(v))==200 and (fid[v]==-1).all()
        assert np.all(np.bincount(cache['fold_id'])==40)
        p[v]=cache['va'];pt.append(cache['te']);fid[v]=f
        for k in configs:
            state=fit(k,cache['inner'],m[a],y[a])
            oof[k][v],w=infer(k,state,p[v],m[v])
            if k=='DCR':wt[v]=w
        print('outer meta',f,flush=True)
    assert min(fid)>=0
    pt=np.mean(pt,0)
    old=read(112479,'oof',train)
    oof['original']=np.array([float(r['EB+0.3']) for r in old])
    grid=[];locked={}
    for k in configs:
        cand=[metric(k,oof[k],i/40,y,fid) for i in range(6,27)]
        grid+=cand
        locked[k]=max(cand,key=rank) if k!='original' else cand[10]
    save('grid.csv',grid);save('locked.csv',list(locked.values()))
    models={k:fit(k,p,m,y) for k in configs}
    (out/'fusion.json').write_text(json.dumps(models))
    (out/'primary.json').write_text(json.dumps(dict(model='DCR',t=locked['DCR']['t'],source=sys.argv[1])))
    print('LOCK',locked['DCR'],flush=True)
    models=json.loads((out/'fusion.json').read_text())
    scores={}
    for k in configs:
        scores[k],w=infer(k,models[k],pt,mt)
        if k=='DCR':wtest=w
    oldtest=read(112479,'test',test)
    scores['original']=np.array([float(r['EB+0.3']) for r in oldtest])
    truth=np.array([r['label']=='CVST' for r in test],int)
    for name,data,xx,ww,probs,yy,fold in [('oof',train,p,wt,oof,y,fid),('test',test,pt,wtest,scores,truth,None)]:
        assert np.allclose(ww.sum(1),1)
        save(name+'.csv',[dict(label=r['label'],case=r['case'],fold=int(fold[i]) if fold is not None else '',
            **{k:float(probs[k][i]) for k in configs},**{'base_'+k:xx[i,j] for j,k in enumerate(names)},
            **{'w_'+k:ww[i,j] for j,k in enumerate(names)}) for i,r in enumerate(data)])
        save(name+'_040.csv',[metric(k,probs[k],.4,yy,fold) for k in configs])
        measures=[metric(k,probs[k],locked[k]['t'],yy,fold) for k in configs]
        save(name+'_metrics.csv',measures)
        print(name,measures[7],'max baseline difference',np.abs(probs['fixed']-probs['original']).max())
        ref=read(112479,name,data);brain=read(112691,name,data)
        for j,key in enumerate(['EB','E_RF','deep','ROI','VOL']):
            original=np.array([float(r[key]) for r in (ref if j<3 else brain)])
            print(key,'max abs',np.max(np.abs(xx[:,j]-original)))
if __name__=='__main__':main()
