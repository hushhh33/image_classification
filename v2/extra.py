import os,sys,csv,json
from pathlib import Path
import numpy as np, scipy.ndimage as nd, nibabel as nib
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from concurrent.futures import ProcessPoolExecutor
import joblib
root=Path(os.environ.get('ICH_ROOT', str(Path.home() / 'ich_course')))
out=root/('run_'+os.environ['SLURM_JOB_ID'])
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
def extra(r):
    path=root/r['split']/r['label']/r['case']
    def read(p):return nib.as_closest_canonical(nib.load(p)).get_fdata(dtype=np.float32)
    x=read(path);m=read(str(path).replace('.nii','-roi.nii'))>0
    s,t,d=r['spacing']
    edge=[];inner=[];outer=[];texture=[]
    for z in np.flatnonzero(m.any((0,1))):
        mask=m[:,:,z];a=x[:,:,z]
        i,j=np.where(mask)
        sl=np.s_[max(0,i.min()-12):i.max()+13,max(0,j.min()-12):j.max()+13]
        mask=mask[sl];a=a[sl]
        area=mask.sum()*s*t
        per=sum(np.count_nonzero(np.diff(np.pad(mask,1),axis=k))*v for k,v in enumerate([t,s]))
        sizes=np.bincount(nd.label(mask,np.ones((3,3)))[0].ravel())[1:]
        edge.append([area,4*np.pi*area/per**2,sizes.max()/sizes.sum(),len(sizes),np.mean(a[mask]<40),np.std(a[mask].clip(0,100))])
        border=mask&~nd.binary_erosion(mask,iterations=3)
        ring=nd.binary_dilation(mask,iterations=3)&~mask
        inner.extend(a[border].clip(0,100));outer.extend(a[ring&(a>0)&(a<100)])
        texture.extend(np.abs(nd.gaussian_laplace(a.clip(0,100),1.5))[mask])
    edge=np.array(edge)
    e=np.r_[edge[edge[:,0].argmax()],edge.mean(0),edge.std(0),
            np.percentile(inner,[10,50,90]),np.percentile(outer or [35],[10,50,90]),
            np.percentile(texture,[25,50,90]),np.median(inner)-np.median(outer or [35])]
    # Sample slices in physical depth; exclude lesion, skull and exterior.
    a=x[::2,::2];bone=a>200
    valid=np.where(bone.sum((0,1))*4*s*t>500)[0]
    top=valid[-1] if len(valid) else x.shape[2]-1
    b=[]
    for depth in ([15,25,35,45],[50,60,70,80]):
        group=[]
        for z in np.unique(np.clip(top-np.rint(np.array(depth)/d).astype(int),0,top)):
            im=a[:,:,z];h=bone[:,:,z]
            skull=nd.binary_fill_holes(nd.binary_closing(h,iterations=4))
            dist=nd.distance_transform_edt(~h,sampling=(2*s,2*t))
            ok=skull&~m[::2,::2,z]&(im>=0)&(im<100)
            v=im[ok&(dist>5)]
            w=im[ok&(dist>2)&(dist<=8)]
            if len(v)<1000 or len(w)<100:continue
            group.append([np.mean(v<15),np.mean(v<25),np.mean(v>45),np.mean(v>55),np.mean(w>55),
                          np.mean(w<20),*np.percentile(v,[10,50,90,98]),np.std(v)])
        b.extend(np.median(group,0) if group else np.full(11,np.nan))
    return e,b

def save(name,records):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def metrics(y,p,t):
    q=p>=t
    tp=int(q[y==1].sum());fp=int(q[y==0].sum())
    return dict(acc=float((q==y).mean()),rec=tp/int(y.sum()),spec=1-fp/int((y==0).sum()),auc=roc_auc_score(y,p),tp=tp,fp=fp)
def rank(r):
    ok=r['rec']>=.86 and r['spec']>=.94
    return ok,r['acc'] if ok else (r['rec']+r['spec'])/2,r['rec'],r['auc'],-r['sd']
def main():
    out.mkdir()
    with ProcessPoolExecutor(8) as pool:
        e,b=map(np.array,zip(*pool.map(extra,rows)))
    print('missing',np.isnan(b).any(1).sum(),flush=True)
    np.savez(out/'extra.npz',e=e,b=b)
    cols=json.loads((root/'run_112445/linear.json').read_text())['features']
    base=np.array([[r[k] for k in cols] for r in rows])
    tr,te=[np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ['Train','Test']]
    y=np.array([rows[i]['label']=='CVST' for i in tr],int)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=2026).split(tr,y))
    deep=[]
    for f,idx in [('oof',tr),('test',te)]:
        data=list(csv.DictReader((root/'run_112468'/(f+'.csv')).open()))
        assert len(data)==len(idx) and all((r['label'],r['case'])==(rows[i]['label'],rows[i]['case']) for r,i in zip(data,idx))
        deep.append(np.array([(float(r['R'])+float(r['GRC']))/2 for r in data]))
    probs={'deep':deep}
    for key,x in [('base',base),('E',np.c_[base,e]),('B',np.c_[base,b]),('EB',np.c_[base,e,b])]:
        p=np.zeros((3,len(y)));pt=[]
        for f,(a,v) in enumerate(folds):
            med=np.nanmedian(x[tr[a]],0)
            xx=np.where(np.isnan(x),med,x)
            models=[make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=2000)),
                    ExtraTreesClassifier(n_estimators=300,min_samples_leaf=2,random_state=42+f),
                    RandomForestClassifier(n_estimators=300,min_samples_leaf=2,random_state=42+f)]
            for j,clf in enumerate(models):
                clf.fit(xx[tr[a]],y[a])
                p[j,v]=clf.predict_proba(xx[tr[v]])[:,1]
            pt.append([clf.predict_proba(xx[te])[:,1] for clf in models])
            joblib.dump((med,models),out/f'{key}_{f}.joblib',compress=3)
        pt=np.mean(pt,0)
        for i,k in enumerate(['LR','ET','RF']):probs[key+'_'+k]=(p[i],pt[i])
        probs[key]=(p.mean(0),pt.mean(0))
        for w in [.15,.30]:
            probs[key+'+'+str(w)]=tuple((1-w)*z+w*l for z,l in zip(probs[key],deep))
    grid=[];chosen=[]
    for k,(p,_) in probs.items():
        for i in range(6,27):
            t=i/40
            sd=float(np.std([np.mean((p[v]>=t)==y[v]) for _,v in folds],ddof=1))
            grid.append(dict(name=k,t=t,sd=sd,**metrics(y,p,t)))
        chosen.append(max(grid[-21:],key=rank))
    primary=max([r for r in chosen if '+' in r['name']],key=rank)
    save('grid.csv',grid);save('locked.csv',chosen)
    (out/'primary.json').write_text(json.dumps(primary,indent=2))
    print('LOCK',primary,flush=True)
    yt=np.array([rows[i]['label']=='CVST' for i in te],int)
    results=[dict(name=r['name'],t=r['t'],**metrics(yt,probs[r['name']][1],r['t'])) for r in chosen]
    save('evaluation.csv',results)
    for j,idx in enumerate([tr,te]):
        save(['oof.csv','test.csv'][j],[dict(label=rows[i]['label'],case=rows[i]['case'],
             **{k:float(pair[j][l]) for k,pair in probs.items()}) for l,i in enumerate(idx)])
    print('TEST',next(r for r in results if r['name']==primary['name']))
if __name__=='__main__':main()
