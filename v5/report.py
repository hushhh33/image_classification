from pathlib import Path
import csv,json,sys
import numpy as np
root=Path(sys.argv[1])
def read(p):return list(csv.DictReader(open(p)))
def key(r):return r['label'],r['case']
def pct(x):return f'{float(x):.2%}'
for name,n in [('oof',200),('test',202)]:
    rows=read(root/(name+'.csv'))
    metrics=read(root/(name+'_metrics.csv'))
    assert len(rows)==len(set(map(key,rows)))==n and len(metrics)==16
    prior={key(r):r for r in read(Path('run_112479')/(name+'.csv'))}
    y=np.array([r['label']=='CVST' for r in rows])
    scores={m['model']:np.array([float(r[m['model']]) for r in rows]) for m in metrics}
    for k in ['EB','EB+0.3']:
        assert np.allclose(scores[k],[float(prior[key(r)][k]) for r in rows],atol=1e-9)
    for m in metrics:
        k=m['model'];p=scores[k];q=p>=.4
        assert np.isfinite(p).all() and ((0<=p)&(p<=1)).all()
        if k.startswith('EB_'):assert np.allclose(p,.7*scores['EB']+.3*scores[k[3:]],atol=1e-7)
        dif=p[y,None]-p[None,~y]
        auc=(dif>0).mean()+.5*(dif==0).mean()
        assert np.allclose([float(m[z]) for z in ['acc','rec','spec','auc','tp','fp']],
               [(q==y).mean(),q[y].mean(),1-q[~y].mean(),auc,q[y].sum(),q[~y].sum()])
    if name=='oof':cv=metrics
print('## 18　V5 结果与逐例复核')
print('\n所有判定统一为分数 ≥ 0.40。EB 下划线后的字母表示分配 30% 权重的图像模型。EB+0.3 为上一轮探索性参照。')
print('\n|模型|折外准确率 ± 标准差|折外召回|Test 准确率|CVST 召回|PICH 特异度|AUC|命中 / 误报|')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
for a,b in zip(cv,metrics):
 assert a['model']==b['model']
 print(f"|{a['model']}|{pct(a['acc'])} ± {pct(a['sd'])}|{pct(a['rec'])}|{pct(b['acc'])}|{pct(b['rec'])}|{pct(b['spec'])}|{float(b['auc']):.3f}|{b['tp']} / {b['fp']}|")
prior={key(r):float(r['p_cvst']) for r in read('run_112445/test.csv')}
old=scores['EB+0.3']>=.4
new=scores['EB_AX_HC']>=.4
lr=np.array([prior[key(r)]>=.5 for r in rows])
fn=y&~old;fp=~y&old&~lr;shared=~y&old&lr
assert (fn.sum(),fp.sum(),shared.sum())==(11,6,5)
print(f'\n主方案 EB_AX_HC 识别正确 {(new==y).sum()}/202。原 11 例漏判找回 {(fn&new).sum()} 例，新增漏判 {(y&old&~new).sum()} 例。6 例新增误报中纠正 {(fp&~new).sum()} 例，5 例旧误报中纠正 {(shared&~new).sum()} 例，另有 {(~y&~old&new).sum()} 例从正确变误报。')
rng=np.random.default_rng(2026)
for name,mask in [('准确率',np.ones(len(y),bool)),('召回率',y)]:
 d=(new==y).astype(int)[mask]-(old==y).astype(int)[mask]
 lo,hi=np.percentile(rng.choice(d,(10000,len(d))).mean(1)*100,[2.5,97.5])
 print(f'\n相对 EB+0.3，{name}变化 {d.mean()*100:+.2f} 个百分点，病例配对 bootstrap 95% 描述性区间 [{lo:.2f}, {hi:.2f}]。')
print('\n### 相同划分和阈值下的模块增量')
for k,j in [('AX','X'),('AX_SC','AX'),('AX_HC','AX_SC'),('AX_HC','X_HC'),('EB_AX_HC','EB_AX'),('EB_AX_HC','EB_X_HC')]:
 a=scores[k]>=.4;b=scores[j]>=.4
 print(f'\n- {j} → {k}，正确数 {int((a==y).sum()-(b==y).sum()):+d}，CVST 命中 {int(a[y].sum()-b[y].sum()):+d}，PICH 误报 {int(a[~y].sum()-b[~y].sum()):+d}。')
audit=read('v4/private_errors.csv')
lookup={key(r):r for r in rows}
for r in audit:
 item=lookup['CVST' if r['group']=='FN' else 'PICH',r['case']]
 r.update({k:item[k] for k in ['VOL','ROI','X','AX','AX_SC','AX_HC','X_HC','EB_AX_HC']})
 r['corrected']=int((float(r['EB_AX_HC'])>=.4)==(r['group']=='FN'))
with (root/'private_migration.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=audit[0]);w.writeheader();w.writerows(audit)
