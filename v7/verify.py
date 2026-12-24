from pathlib import Path
import json,sys,numpy as np
d=Path(sys.argv[1])
def read(k):return json.loads((d/(k+'.json')).read_text())
o=read('oof')
y,fold,pairs,vol,x,ds,dev,ex=[np.array(o[k]) for k in ['y','fold','pairs','volume','x','dist','dev','outside']]
assert (fold>=0).all() and len(y)==200 and sum(y)==50
a,b=pairs.T
assert len(set(pairs.flatten()))==pairs.size and (fold[a]==fold[b]).all() and y[a].all() and not y[b].any()
assert np.max(abs(np.log(vol[a]/vol[b])))<=np.log(1.25)
M=read('metrics');S=read('shift')
groups=['full','aug','drop','mlp','mix']
for path in sorted(d.glob('*.json')):
    info=read(path.stem)
    if 'grid' not in info:continue
    u=np.array(info['source'])
    assert sorted(sum(info['inner'],[]))==sorted(set(u)) and len(u)==len(set(u))
    assert len(info['grid'])==16*17
    for k,g in info['choices'].items():
        assert g==max([v for v in info['grid'] if v['cfg'][0] in (groups if k=='select' else [k])],key=lambda v:v['score'])
    g=info['choices']['select']
    if path.stem.startswith('outer'):
        j=int(path.stem[-1])
        assert set(u)==set(np.flatnonzero(fold!=j)) and (np.array(o['t']['select'])[fold==j]==g['t']).all()
    if path.stem in S:
        h=vol if path.stem.startswith('volume') else np.array(o['spacing'])
        assert set(u)==set(np.flatnonzero((h<=S[path.stem]['cut'])==bool(int(path.stem[-1]))))
    print(path.stem,g['cfg'],g['t'],len(info['pairs']),round(g['score'][0],4))
for k,m in M.items():
    p=np.array(o['p'][k]);t=np.array(o['t'][k])
    for i,key in enumerate(['clean','erode','dilate','open','close','shift','matched']):
        u=pairs.flatten() if i==6 else np.arange(len(y))
        z=p[u,i%6];yy=y[u];h=z>=t[u]
        r=h[yy==1].mean();s=(~h[yy==0]).mean()
        diff=z[yy==1,None]-z[yy==0]
        assert np.allclose([r,s,(r+s)/2,(h==yy).mean(),(diff>0).mean()+.5*(diff==0).mean(),(h!=(p[u,0]>=t[u])).sum()],[m[key][q] for q in ['rec','spec','ba','acc','auc','flip']])
    print(k,*[round(m['clean'][q]*100,2) for q in ['acc','rec','spec','auc']],*[round(m[q]['ba']*100,2) for q in list(m)[:-1]],round(np.std([w['acc'] for w in m['folds']],ddof=1)*100,2))
print('match',len(a),np.median(vol[y==1]),np.median(vol[y==0]),np.median(vol[a]),np.median(vol[b]),np.median(np.exp(abs(np.log(vol[a]/vol[b])))),o['empty'])
for k,m in M['select'].items():
    if k=='folds':print([(w['tp'],w['fp']) for w in m]);continue
    print(k,m['tp'],m['fp'],m['flip'],round(m['auc'],4))
for k,v in S.items():
    print(k,v['cut'],v['source'],v['target'],v.get('results',{}).get('select'))
    print([(h,round(r['ba'],3)) for h,r in v.get('results',{}).items()])
pred=np.array(o['p']['select'])[:,0]>=np.array(o['t']['select'])
for c in [1,0]:
    err=(y==c)&(pred!=y);ok=(y==c)&(pred==y)
    for g in [err,ok]:
        print(c,g.sum(),np.median(ds[g],axis=0),sum(ds[g,0]>ds[g,1]),sum(ex[g].any(1)),np.median(ex[g].sum(1)),np.median(vol[g]))
    gap=np.median(dev[err],0)-np.median(dev[ok],0)
    print([(o['names'][i],round(float(gap[i]),2),round(float(np.median(x[err,i])),3),round(float(np.median(x[ok,i])),3),int(ex[err,i].sum())) for i in np.argsort(-abs(gap))[:6]])
m=M['select']['clean']
for q in [.1,.25,.5]:print(q,m['rec']*q/(m['rec']*q+(1-m['spec'])*(1-q)))
print('verified')
