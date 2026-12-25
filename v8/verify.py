import numpy as np,json,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(k):return json.loads((root/(k+'.json')).read_text())
o=read('oof');M=read('metrics')
y,v,g,f,qc=[np.array(o[k]) for k in ['y','vol','group','fold','qc']]
assert np.array_equal(g,2*y+(v>21.73)) and len(y)==200 and y.sum()==50
assert (qc[:,1]>=qc[:,0]-1e-6).all()
print('group',np.bincount(g),'quality',np.median(qc,0),'limits',np.sum(abs(qc[:,2])==17),np.sum(abs(qc[:,3])==9))
P,T=[{k:np.array(a) for k,a in o[q].items()} for q in ['p','t']]
def combine(p):
    a={k:np.array(v) for k,v in p.items()}
    for k in p:
        if k=='LR':continue
        for w in [.25,.5]:a[k+str(w)]=(1-w)*a['LR']+w*a[k]
    return a
for i in range(6):
    d=read('outer'+str(i) if i<5 else 'final')
    u=np.array(d['u']);q=combine(d['p'])
    assert np.array_equal(np.sort(u),np.flatnonzero(f!=i)) and sorted(sum(d['folds'],[]))==sorted(u)
    assert len(q)==28 and len(d['grid'])==476
    for r in d['grid']:
        h=q[r['name']]>=r['t']
        ok=h==y[u]
        rates=[ok[g[u]==k].mean() for k in range(4)]
        ba=(h[y[u]==1].mean()+1-h[y[u]==0].mean())/2
        assert np.allclose(rates,r['r']) and np.allclose([(ba+min(rates[0],rates[3]))/2,min(rates),ok.mean(),-abs(r['t']-.5)],r['score'])
    for k,b in d['best'].items():
        assert b==max([r for r in d['grid'] if k=='selected' or r['name']==k],key=lambda r:r['score'])
        if i<5:
            assert (T[k][f==i]==b['t']).all() and np.allclose(P[k][f==i],P[b['name']][f==i])
    b=d['best']['selected']
    print(i,b['name'],b['t'],round(b['score'][0],4),np.bincount(g[f==i],minlength=4))
for k,p in combine({k:P[k] for k in d['p']}).items():assert np.allclose(p,P[k])
base=(P['LR']>=T['LR'])==y
lines=['|候选|准确率 ± SD|召回|特异度|AUC|大 CVST|小 PICH|小 CVST|大 PICH|纠正/新增|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,m in M.items():
    p=P[k];ok=(p>=T[k])==y
    diff=p[y==1,None]-p[y==0]
    assert np.allclose([ok.mean(),ok[y==1].mean(),ok[y==0].mean(),(diff>0).mean()+.5*(diff==0).mean(),np.std([ok[f==j].mean() for j in range(5)],ddof=1)],[m[t] for t in ['acc','rec','spec','auc','sd']])
    c=[sum(ok[g==j]) for j in range(4)]
    assert c==m['correct']
    fixed=sum(ok&~base);new=sum(~ok&base)
    lines.append(f"|{k}|{ok.mean():.1%} ± {m['sd']:.2%}|{m['rec']:.1%}|{m['spec']:.2%}|{m['auc']:.3f}|{c[3]}|{c[0]}|{c[2]}|{c[1]}|{fixed}/{new}|")
    if k in ['selected','LCD','LCD0.25','LCD0.5','LR',b['name']]:
        print(k,[(int(sum(ok&~base&(g==j))),int(sum(~ok&base&(g==j)))) for j in range(4)])
checks=read('checks')
assert len(checks)==len(set((l[0],l[1]) for l in checks))==60
a=np.array([l[2:] for l in checks]);assert (a>0).all()
print('gradient and update minima',a.min(0))
print('verified')
(root/'table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
