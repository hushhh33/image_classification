from verify import *
def auc(p,a,b):
    d=p[a,None]-p[b]
    return ((d>0)+.5*(d==0)).mean()
for k in ['LR','last','multi','reg','S','SC','SD','SCD','L','LCD','LCD0.25','SD0.25','selected']:
    p=P[k];h=p>=T[k];ok=h==y
    print(k,'auc big/small/hard',*[round(auc(p,g==a,g==b),3) for a,b in [(3,1),(2,0),(3,0)]],
      'big FN margins',np.round(np.sort((p-T[k])[(g==3)&~ok]),3),'correct fixed .35',[(p[g==3]>=.35).sum(),(p[g==0]<.35).sum()])
    if k in ['LR','LCD0.25','selected']:
        print('fold threshold', [float(T[k][f==j][0]) for j in range(5)])
for j in [0,1,2,3]:
    hit=(abs(qc[:,2])==17)|(abs(qc[:,3])==9)
    print('boundary group',j,sum(hit&(g==j)))
print('same missed big all models',sum((g==3)&np.logical_and.reduce([P[k]<T[k] for k in P])))
print('same small FP all models',sum((g==0)&np.logical_and.reduce([P[k]>=T[k] for k in P])))
