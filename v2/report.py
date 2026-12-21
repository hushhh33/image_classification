import numpy as np,json,csv,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(k):return list(csv.DictReader((root/(k+'.csv')).open()))
locked=read('locked')
primary=json.loads((root/'primary.json').read_text())
test=read('test');oof=read('oof');ev=read('evaluation')
old=list(csv.DictReader(open('run_112445/test.csv')))
assert len(test)==202 and len(oof)==200 and len(locked)==29
old={(r['label'],r['case']):float(r['p_cvst']) for r in old}
assert all(abs(float(r['LR'])-old[r['label'],r['case']])<1e-9 for r in test)
def labels(data):return np.array([r['label']=='CVST' for r in data])
def predict(data,k,t):return np.array([float(r[k])>=float(t) for r in data])
def score(data,r):
    y=labels(data);p=predict(data,r['name'],r['t'])
    assert ((p==y).mean()-float(r['acc']))**2<1e-14
    assert (p&y).sum()==int(r['tp']) and (p&~y).sum()==int(r['fp'])
for r in locked:score(oof,r)
for r in ev:score(test,r)
y=labels(test);a=predict(test,'LR',.5);b=predict(test,primary['name'],primary['t'])
def pct(x):return f'{100*float(x):.2f}%'
print('## 05　实测结果')
print('主融合方案为 **'+primary['name']+'**，加号后为深度概率权重，其余权重分配给 LR。阈值由训练折外预测确定。')
print()
print('|分支|阈值|折外准确率 ± 折间标准差|折外召回|Test 准确率|CVST 召回|PICH 特异度|AUC|命中 / 误报|')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for r,s in zip(locked,ev):
 if '+' in r['name'] and r['name']!=primary['name']:continue
 print('|{}|{}|{} ± {}|{}|{}|{}|{}|{:.3f}|{} / {}|'.format(r['name'],r['t'],pct(r['acc']),pct(r['sd']),pct(r['rec']),pct(s['acc']),pct(s['rec']),pct(s['spec']),float(s['auc']),s['tp'],s['fp']))
print('\n### 统一阈值 0.50 的模块消融')
print('|分支|Test 准确率|CVST 召回|误报|')
print('|---|---:|---:|---:|')
for r in ev[len(locked):]:
 print('|{}|{}|{}|{}|'.format(r['name'],pct(r['acc']),pct(r['rec']),r['fp']))
print(f'\n原先 19 例漏判中找回 {sum(y&~a&b)} 例，原先正确识别的 33 例中新增漏判 {sum(y&a&~b)} 例。PICH 中纠正 {sum(~y&a&~b)} 例，新增误报 {sum(~y&~a&b)} 例。')
rng=np.random.default_rng(2026)
for name,mask in [('准确率',np.ones(len(y),bool)),('CVST 召回率',y)]:
 delta=(b==y).astype(int)[mask]-(a==y).astype(int)[mask]
 low,high=np.percentile(rng.choice(delta,(10000,len(delta))).mean(1)*100,[2.5,97.5])
 print(f'\n相对最初 LR，{name}变化 {delta.mean()*100:+.2f} 个百分点，配对病例 bootstrap 95% 区间 [{low:.2f}, {high:.2f}] 个百分点。')
