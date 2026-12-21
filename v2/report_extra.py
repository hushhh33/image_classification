from pathlib import Path
import json,csv,sys
import numpy as np
root=Path(sys.argv[1])
def read(k):return list(csv.DictReader((root/(k+'.csv')).open()))
primary=json.loads((root/'primary.json').read_text())
locked=read('locked');ev=read('evaluation')
old={(r['label'],r['case']):float(r['p_cvst']) for r in csv.DictReader(open('run_112445/test.csv'))}
assert len(locked)==len(ev)==25
for name,results in [('oof',locked),('test',ev)]:
 data=read(name)
 y=np.array([r['label']=='CVST' for r in data])
 assert len(data)==(200 if name=='oof' else 202)
 for r in results:
    k=r['name']
    p=np.array([float(i[k]) for i in data])
    if '+' in k:
        base,w=k.split('+');w=float(w)
        assert np.allclose(p,[(1-w)*float(i[base])+w*float(i['deep']) for i in data])
    pred=p>=float(r['t'])
    assert abs(float(r['acc'])-(y==pred).mean())<1e-10
    assert int(r['tp'])==sum(pred&y) and int(r['fp'])==sum(pred&~y)
a=np.array([old[i['label'],i['case']]>=.5 for i in data])
b=np.array([float(i[primary['name']])>=primary['t'] for i in data])
print('## 07　补充实验实测')
print(f"\n锁定 **{primary['name']}**，阈值 {primary['t']}。正确 {sum(y==b)}/202，CVST 命中 {sum(y&b)}/52，PICH 命中 {sum(~y&~b)}/150。")
print('\n|组合|阈值|折外准确率 ± 折间标准差|折外召回|Test 准确率|CVST 召回|特异度|AUC|')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for r,s in zip(locked,ev):
 if '_' in r['name'] or ('+' in r['name'] and r['name']!=primary['name']):continue
 print('|{}|{}|{:.2%} ± {:.2%}|{:.2%}|{:.2%}|{:.2%}|{:.2%}|{:.3f}|'.format(r['name'],r['t'],*map(float,[r['acc'],r['sd'],r['rec'],s['acc'],s['rec'],s['spec'],s['auc']])))
print(f'\n原 19 例漏判找回 {sum(y&~a&b)} 例，新增漏判 {sum(y&a&~b)} 例。纠正原误报 {sum(~y&a&~b)} 例，新增误报 {sum(~y&~a&b)} 例。')
rng=np.random.default_rng(2026)
for name,mask in [('准确率',np.ones(len(y),bool)),('召回率',y)]:
 delta=(b==y).astype(int)[mask]-(a==y).astype(int)[mask]
 lo,hi=np.percentile(rng.choice(delta,(10000,len(delta))).mean(1)*100,[2.5,97.5])
 print(f'\n{name}变化 {delta.mean()*100:+.2f} 个百分点，95% 配对重采样区间 [{lo:.2f}, {hi:.2f}]。')
