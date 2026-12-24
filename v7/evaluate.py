import os,sys,json,joblib
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

root=Path(os.environ['ICH_ROOT'])
out=root/('run_'+os.environ['SLURM_JOB_ID']);out.mkdir()
def save(name,obj):
    (out/(name+'.json')).write_text(json.dumps(obj,indent=1,allow_nan=False,default=lambda a:a.tolist()))
data,empty=zip(*(json.loads(l) for l in (root/('run_'+sys.argv[1])/'train.jsonl').read_text().splitlines()))
rows=[r[0] for r in data]
assert len({r['digest'] for r in rows})==len(rows)==200
assert all(all(t['split']=='Train' and t['digest']==r[0]['digest'] and t['label']==r[0]['label'] for t in r) for r in data)
y=np.array([r['label']=='CVST' for r in rows],int)
assert y.sum()==50 and {r['label'] for r in rows}=={'CVST','PICH'}
names=[k for k in rows[0] if k.startswith(('shape','core','context','position'))]
assert len(names)==63,len(names)
X=np.array([[[t[k] for k in names]+t['spacing']+t['dims'] for t in r] for r in data])
assert np.isfinite(X).all()
vol=X[:,0,names.index('shape_ml')]
z=X[:,0,65]
n=len(y);ids=np.arange(n)
families=['full','drop','aug','mlp','mix']
control=['size','scan','shape']
configs=[(k,c) for k in families+control for c in ([.02,.08,.32] if k in families[:3] else [16,32] if k in families else [.08])]
scenes=['clean','erode','dilate','open','close','shift','matched']
T=np.arange(8,25)/40
def match(u):
    a,b=[u[y[u]==k] for k in [1,0]]
    d=np.abs(np.log(vol[a,None]/vol[b]))
    i,j=linear_sum_assignment(np.where(d<=np.log(1.25),d,1000))
    ok=d[i,j]<=np.log(1.25)
    return np.array([a[i[ok]],b[j[ok]]]).T
def fit(u,v):
    pred={};models={}
    for k,c in configs:
        if k=='mix':
            pred[k,c]=(pred['full',.08]+pred['mlp',c])/2
            models[k,c]=[models['full',.08],models['mlp',c]]
            continue
        cols=[j for j,h in enumerate(names) if k not in ('shape','drop') or h.startswith('shape')==(k=='shape')]
        if k=='size':cols=[names.index('shape_ml')]
        if k=='scan':cols=list(range(63,69))
        m=3 if k=='aug' else 1
        clf=MLPClassifier(hidden_layer_sizes=(c,),solver='lbfgs',alpha=1.,max_iter=10000,max_fun=50000,random_state=2026) if k=='mlp' else LogisticRegression(C=c,max_iter=2000)
        model=make_pipeline(StandardScaler(),clf)
        model.fit(X[u,:m][:,:,cols].reshape(-1,len(cols)),np.repeat(y[u],m))
        pred[k,c]=model.predict_proba(X[v][:,:,cols].reshape(-1,len(cols)))[:,1].reshape(len(v),6)
        models[k,c]=[(cols,model)]
    return pred,models
def splits(u,count):
    for a,b in StratifiedKFold(count,shuffle=True,random_state=2026).split(u,y[u]):
        assert not np.intersect1d(u[a],u[b]).size
        yield u[a],u[b]
def select(u,tag):
    p={cfg:np.full((n,6),np.nan) for cfg in configs}
    inner=[]
    for a,b in splits(u,4):
        inner.append(b)
        q,_=fit(a,b)
        for cfg in configs:p[cfg][b]=q[cfg]
    assert np.array_equal(np.sort(np.concatenate(inner)),np.sort(u))
    pairs=match(u)
    grid=[]
    for cfg in configs:
        assert np.isfinite(p[cfg][u]).all()
        h=p[cfg][:,:,None]>=T
        r=h[u[y[u]==1]].mean(0);s=1-h[u[y[u]==0]].mean(0)
        ba=(r+s)/2
        if len(pairs):ba=np.vstack([ba,(h[pairs[:,0],0].mean(0)+1-h[pairs[:,1],0].mean(0))/2])
        for i,t in enumerate(T):
            score=np.round([ba[:,i].min(),ba[:,i].mean(),r[0,i],-abs(t-.5)],12).tolist()
            grid.append(dict(cfg=cfg,t=t,score=score,ba=ba[:,i]))
    choices={k:max((g for g in grid if g['cfg'][0] in (families if k=='select' else [k])),key=lambda g:g['score']) for k in ['select']+families+control}
    save(tag,dict(source=u,inner=inner,pairs=pairs,choices=choices,grid=grid))
    return choices
def metrics(a,p,t):
    h=p>=t;pos=y[a]==1
    r=h[pos].mean();s=1-h[~pos].mean()
    return dict(n=len(a),pos=pos.sum(),tp=h[pos].sum(),fp=h[~pos].sum(),acc=(h==pos).mean(),rec=r,spec=s,ba=(r+s)/2,auc=roc_auc_score(pos,p))
fold=np.full(n,-1);P={};F={};pairs=[];choices=[]
dist=np.zeros((n,2));outside=np.zeros((n,63),bool);dev=np.zeros((n,63))
for j,(a,b) in enumerate(splits(ids,5)):
    fold[b]=j
    ch=select(a,'outer'+str(j));choices.append(ch)
    q,models=fit(a,b)
    for k,g in ch.items():
        P.setdefault(k,np.zeros((n,6)))[b]=q[g['cfg']]
        F.setdefault(k,np.zeros(n))[b]=g['t']
    pairs.extend(match(b))
    x=X[:,0,:63]
    scaled=StandardScaler().fit(x[a]).transform(x)
    for i in b:
        for h in [0,1]:
            r=a[y[a]==(y[i]^h)]
            dist[i,h]=cdist(scaled[[i]],scaled[r]).min()
            if h==0:
                outside[i]=(x[i]<x[r].min(0))|(x[i]>x[r].max(0))
                dev[i]=scaled[i]-np.median(scaled[r],axis=0)
    print(j,ch['select']['cfg'],ch['select']['t'])
assert (fold>=0).all()
pairs=np.array(pairs);m=pairs.flatten()
assert len(set(m))==len(m)
report={}
for k,p in P.items():
    t=F[k];report[k]={}
    for j,key in enumerate(scenes):
        a,col=(m,0) if j==6 else (ids,j)
        report[k][key]=dict(**metrics(a,p[a,col],t[a]),flip=((p[a,col]>=t[a])!=(p[a,0]>=t[a])).sum())
    report[k]['folds']=[metrics(b,p[b,0],t[b]) for b in [ids[fold==i] for i in range(5)]]
save('metrics',report)
save('oof',dict(y=y,fold=fold,p=P,t=F,pairs=pairs,volume=vol,spacing=z,dist=dist,outside=outside,names=names,dev=dev,x=X[:,0,:63],empty=np.sum(empty,0)))
final=select(ids,'final')['select']
_,models=fit(ids,ids)
joblib.dump((names,final,models[final['cfg']]),out/'final.joblib')
cols,g,mm=joblib.load(out/'final.joblib')
assert np.allclose(np.mean([model.predict_proba(X[:,0,idx])[:,1] for idx,model in mm],axis=0),_[g['cfg']][:,0])
print('final',final)
shift={}
for key,d in [('volume',vol),('spacing',z)]:
    low=d<=np.median(d)
    for side in [0,1]:
        tag=key+str(side);a=ids[low==bool(side)];b=ids[low!=bool(side)]
        info=dict(cut=np.median(d),source=np.bincount(y[a],minlength=2),target=np.bincount(y[b],minlength=2))
        shift[tag]=info
        if min(*info['source'],*info['target'])<4:continue
        ch=select(a,tag)
        q,_=fit(a,b)
        info['results']={k:dict(**metrics(b,q[g['cfg']][:,0],g['t']),cfg=g['cfg'],t=g['t']) for k,g in ch.items()}
save('shift',shift)
print('verified')
