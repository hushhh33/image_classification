"""Audit geometric coverage without training or tuning on test cases."""
import json,csv,nibabel as nib,numpy as np
from pathlib import Path
data={(r['label'],r['case']):r for r in map(json.loads,open('features.jsonl')) if r['split']=='Test'}
old={(r['label'],r['case']):float(r['p_cvst']) for r in csv.DictReader(open('run_112445/test.csv'))}
out=[]
for r in csv.DictReader(open('run_112479/test.csv')):
 k=r['label'],r['case']
 path=Path('Test')/k[0]/k[1].replace('.nii','-roi.nii')
 m=nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32)>0
 y=k[0]=='CVST';q=float(r['EB+0.3'])>=.4
 group=('TP' if q else 'FN') if y else ('TN' if not q else 'newFP' if old[k]<.5 else 'oldFP')
 size=m.sum((0,1));idx=np.argsort(-size)[:3];idx=idx[size[idx]>0]
 radius=np.maximum(1,np.rint(50/np.array(data[k]['spacing'][:2])).astype(int))
 total=0
 for z in idx:
    loc=np.argwhere(m[:,:,z]);c=np.rint(loc.mean(0)).astype(int)
    total+=np.all((loc>=c-radius)&(loc<c+radius),axis=1).sum()
 out.append(dict(group=group,case=k[1],levels=(size>0).sum(),layer_fraction=size[idx].sum()/size.sum(),
                 crop_fraction=total/size[idx].sum(),total_fraction=total/size.sum()))
for group in ['FN','TP','newFP','TN','oldFP']:
 a=np.array([list(r.values())[2:] for r in out if r['group']==group])
 print(group,'median',np.round(np.median(a,0),3),'min',np.round(np.min(a,0),3),'under50',sum(a[:,3]<.5))
with open('v4/private_coverage.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
