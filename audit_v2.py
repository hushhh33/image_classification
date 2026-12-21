import csv,json,numpy as np
from pathlib import Path
r=Path('run_112445')
b=json.loads((r/'linear.json').read_text())
rows={(i['split'],i['label'],i['case']):i for i in map(json.loads,open('features.jsonl'))}
for split,file in [('Train','oof'),('Test','test')]:
 d=list(csv.DictReader((r/(file+'.csv')).open()))
 y=np.array([i['label']=='CVST' for i in d])
 p=np.array([float(i['p_cvst']) if split=='Test' else np.mean([float(i[k]) for k in ['p1','p2','p3']]) for i in d])
 x=np.array([[rows[split,i['label'],i['case']][k] for k in b['features']] for i in d])
 z=(x-b['mean'])/b['scale']*b['coef']
 print(split)
 for idx in [y&(p<.5),y&(p>=.5),~y]:
  print(idx.sum(),np.round(np.median(x[idx][:,[b['features'].index(k) for k in ['shape_ml','shape_fill','shape_compact','shape_components','core_median','position_bonemedian']]],0),3),np.round(np.percentile(p[idx],[25,50,75]),3))
  print([round(float(z[idx][:,[k.startswith(g) for k in b['features']]].sum(1).mean()),3) for g in ['shape','core','context','position']])
 for t in [.15,.2,.25,.3,.35,.4,.5]:
  print(t,(p[y]>=t).sum(),(p[~y]>=t).sum())
