import csv,sys,json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit,softmax
root=Path(sys.argv[1])
def read(k):return list(csv.DictReader((root/(k+'.csv')).open()))
def key(r):return r['label'],r['case']
def pct(x):return f'{float(x):.2%}'
def col(data,k):return np.array([float(r[k]) for r in data])
models=json.loads((root/'fusion.json').read_text())
locked={r['model']:r for r in read('locked')}
assert len(locked)==len(models)==15
names=['EB','E_RF','DINO','ROI','VOL']
for data,n in [('oof',200),('test',202)]:
 rows=read(data)
 y=np.array([r['label']=='CVST' for r in rows])
 assert len(set(map(key,rows)))==len(rows)==n
 hist={key(r):float(r['EB+0.3']) for r in csv.DictReader(open('run_112479/'+data+'.csv'))}
 assert np.allclose([hist[key(r)] for r in rows],col(rows,'original'))
 for name in ['_metrics','_040']:
  for r in read(data+name):
   k=r['model'];p=col(rows,k);t=float(r['t']);pred=p>=t
   assert t==(.4 if name=='_040' else float(locked[k]['t']))
   diff=p[y,None]-p[None,~y]
   expected=[(y==pred).mean(),pred[y].mean(),1-pred[~y].mean(),(diff>0).mean()+.5*(diff==0).mean(),
        np.mean((p-y)**2),-np.log(np.where(y,p,1-p)).mean(),pred[y].sum(),pred[~y].sum()]
   assert np.allclose(expected,[float(r[a]) for a in ['acc','rec','spec','auc','brier','nll','tp','fp']],atol=1e-9)
 if data=='oof':
  assert all(sum(r['fold']==str(f) for r in rows)==40 for f in range(5))
  for k in locked:
   def score(t):
    b=col(rows,k)>=t
    rec=b[y].mean();spec=1-b[~y].mean();good=rec>=.88 and spec>=.92
    return good,(b==y).mean() if good else (rec+spec)/2,rec,-abs(t-.4)
   if k!='original':assert max([i/40 for i in range(6,27)],key=score)==float(locked[k]['t'])
feats={key(r):r for r in map(json.loads,open('features.jsonl')) if r['split']=='Test'}
context=np.array([[np.log1p(r['shape_ml']),r['shape_fill'],r['core_median'],r['shape_components'],r['position_bonemedian']] for r in [feats[key(z)] for z in rows]])
base=np.column_stack([col(rows,'base_'+k) for k in names])
maxerr=0
for k,s in models.items():
 if k=='original':continue
 if k.startswith('fixed'):
  p=.7*base[:,0]+.3*base[:,2]
  if k=='fixedCal':p=expit(logit(p.clip(.001,.999))*s['a']+s['b'])
 else:
  x=base[:,s['mask']]
  z=np.c_[context,x,np.std(x,axis=1),abs(base[:,0]-base[:,2])]
  w=softmax(((z-s['mu'])/s['sd']).clip(-3,3)@np.array(s['theta'])+s['offset'],axis=1)
  p=expit((w*(logit(x.clip(.001,.999))*s['a']+s['b'])).sum(1)+s['bias'])
  if k=='DCR':
   weights=w.copy()
   assert np.allclose(w,np.column_stack([col(rows,'w_'+j) for j in names]))
 maxerr=max(maxerr,np.max(abs(p-col(rows,k))))
assert maxerr<1e-9
print('## 23　第六轮完整结果')
print(f'\n重新读取 fusion.json 并在本机计算全部新模型的 Test 概率，最大绝对误差为 {maxerr:.2e}。对 15 组的折外和 Test 两种阈值共 60 行独立复算，指标及阈值核验通过。')
print('\nplain 为学到的全局 logit 加权，D 表示按病例动态加权，C 表示分支校准，R 表示难例排序。uniform 改用全部异类对。two 只保留 EB 和 DINO。noBrain 移除两支 BrainCT-CLIP。noERF 移除边缘随机森林。fixed 为重训后的固定平均，fixedCal 只校准固定平均的输出，original 延用历史结果。')
print('\n|配置|阈值|折外准确率 ± 折间标准差|Test 准确率|CVST 召回|PICH 特异度|命中/误报|AUC|Brier|对数损失|0.40 准确率/召回|')
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for r,c in zip(read('test_metrics'),read('test_040')):
 k=r['model'];o=locked[k]
 print(f"|{k}|{r['t']}|{pct(o['acc'])} ± {pct(o['sd'])}|{pct(r['acc'])}|{pct(r['rec'])}|{pct(r['spec'])}|{r['tp']}/{r['fp']}|{float(r['auc']):.3f}|{float(r['brier']):.4f}|{float(r['nll']):.4f}|{pct(c['acc'])}/{pct(c['rec'])}|")
old=col(rows,'original')>=.4
low=y&(base[:,0]<1/7)
assert low.sum()==7
print('\n### 病例迁移与权重')
rng=np.random.default_rng(2026)
for k in ['DCR','R']:
 q=col(rows,k)>=float(locked[k]['t'])
 print(f'\n{k} 正确 {(q==y).sum()}/202。找回原 11 例漏判中的 {(y&~old&q).sum()} 例，其中受限的 7 例找回 {(low&q).sum()} 例。新增漏判 {(y&old&~q).sum()} 例。旧误报纠正 {(~y&old&~q).sum()} 例，新增误报 {(~y&~old&q).sum()} 例。')
 for metric,mask in [('准确率',np.ones(n,bool)),('召回率',y)]:
  d=(q==y).astype(int)[mask]-(old==y).astype(int)[mask]
  l,h=np.percentile(rng.choice(d,(10000,len(d))).mean(1)*100,[2.5,97.5])
  print(f'\n相对 original 的{metric}变化 {d.mean()*100:+.2f} 个百分点，配对重采样 95% 描述性区间 [{l:.2f}, {h:.2f}]。')
print('\n|DCR 分支|平均权重|第 10–90 百分位|原受限组平均权重|')
print('|---|---:|---:|---:|')
for j,k in enumerate(names):
 w=weights[:,j]
 print(f'|{k}|{w.mean():.1%}|{np.quantile(w,.1):.1%}–{np.quantile(w,.9):.1%}|{w[low].mean():.1%}|')
print(f"\n受限组 DCR 最高概率 {col(rows,'DCR')[low].max():.3f}。重训固定融合与历史预测在 0.40 下有 {sum(old!=(col(rows,'fixed')>=.4))} 例判定不同。")
print('\n低分组的五路分数中位数',np.round(np.median(base[low],axis=0),4))
print('全部低于 0.40 的人数',sum(base[low].max(1)<.4))
print('各路超过或达到 0.40 的人数',(base[low]>=.4).sum(0))
print('R 最高分',col(rows,'R')[low].max())
print('R 与 plain 在 0.35 的判定差异数',sum((col(rows,'R')>=.35)!=(col(rows,'plain')>=.35)))
