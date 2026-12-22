"""Check the matching rule directly against training data and exported fold assignments."""
import json,csv,numpy as np,sys
from pathlib import Path
def key(r):return r['label'],r['case']
train=[r for r in map(json.loads,open('features.jsonl')) if r['split']=='Train']
f=np.array([[np.log1p(r['shape_ml']),r['shape_fill'],r['core_median'],r['shape_components'],r['position_bonemedian']] for r in train])
y=np.array([r['label']=='CVST' for r in train])
rng=np.random.RandomState(2026)
fold=np.empty(len(y),int)
for cls in [y[0],not y[0]]:
  a=np.repeat(np.arange(5),sum(y==cls)//5)
  rng.shuffle(a)
  fold[y==cls]=a
assert len(train)==200
for k in range(5):
 t=fold!=k
 assert sum(y[t])==40 and sum(~y[t])==120
 x=(f[t]-f[t].mean(0))/f[t].std(0,ddof=1)
 d=np.linalg.norm(x[:,None]-x[None,:],axis=2)
 diff=y[t,None]!=y[t][None,:]
 hard=np.sort(np.where(diff,d,np.inf),axis=1)[:,:5]
 assert np.isfinite(hard).all()
 print(k,round(hard.mean(),3),round(d[diff].mean(),3))
