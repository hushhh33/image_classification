# Post hoc descriptive checks only. Never fed back to the selector.
import math
from verify import *
prob=[]
for i in range(len(y)):
    u=fold!=fold[i]
    z=(x[u]-x[i])/x[u].std(0).clip(1e-10)
    r=np.linalg.norm(z,axis=1)
    hi=r[y[u]==1].min()
    k=sum(r[y[u]==0]<hi)
    assert np.allclose(min(ds[i]),min(r))
    prob.append(1-math.comb(120-k,40)/math.comb(120,40))
for c in [1,0]:
    for h in [1,0]:
        mask=(y==c)&((pred!=y)==h)
        print('class/error, probability nearer PICH',c,h,np.mean(np.array(prob)[mask]))
for u,v in [(np.where(y==1)[0],np.where(y==0)[0]),(a,b)]:
    l,r=np.log(vol[u]),np.log(vol[v])
    print('log SMD',(l.mean()-r.mean())/np.sqrt((l.var(ddof=1)+r.var(ddof=1))/2))
print('worst shift+matched+ROI')
for k in M:
    print(k,min([v['results'][k]['ba'] for v in S.values()]+[v['ba'] for key,v in M[k].items() if key!='folds']))
