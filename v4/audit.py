import numpy as np,json,csv
from pathlib import Path
def key(r):return r['label'],r['case']
old={key(r):float(r['p_cvst']) for r in csv.DictReader(open('run_112445/test.csv'))}
feat={key(r):r for r in map(json.loads,open('features.jsonl')) if r['split']=='Test'}
rows=[]
for r in csv.DictReader(open('run_112479/test.csv')):
 k=key(r); f=feat[k];p=old[k];q=float(r['EB+0.3']);y=k[0]=='CVST'
 group=('FN' if q<.4 else 'TP') if y else ('newFP' if p<.5 else 'oldFP') if q>=.4 else 'TN'
 rows.append(dict(group=group,case=k[1],lr=p,eb=float(r['EB']),deep=float(r['deep']),mix=q,
    **{j:f[j] for j in ['shape_ml','shape_fill','shape_components','core_median','position_bonemedian','contextouter_median','shape_dominance']}))
with open('v4/private_errors.csv','w',newline='') as out:
 w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader()
 for r in rows:
  if r['group'] in ('FN','newFP'):w.writerow(r)
for group in ['FN','TP','newFP','TN','oldFP']:
 a=np.array([list(r.values())[2:] for r in rows if r['group']==group])
 print(group,len(a),np.round(np.median(a,0),3),'eb>=.4,deep>=.4,close:',(a[:,1]>=.4).sum(),(a[:,2]>=.4).sum(),(abs(a[:,3]-.4)<.05).sum())
 if group in ('FN','newFP'):print(np.round(a[:,:8],3))
