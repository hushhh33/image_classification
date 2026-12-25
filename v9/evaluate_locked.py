"""One locked evaluation. The private score file stays in the experiment directory."""
import json, os, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from predict import predict
from sklearn.metrics import (roc_auc_score, roc_curve, average_precision_score,
                             brier_score_loss, confusion_matrix)
import numpy as np
import torch
root=Path(os.environ['ICH_ROOT'])
bundle=root/'run_113262'
def score(path):
    return predict(bundle,path)['score']
def main():
    torch.set_num_threads(1)
    for file,expected in {
      'final_G.pt':'5c896ca83f8441ec1eeb503518387228ce0c6bb06222aa9eb7f4f810dedecd14',
      'final.joblib':'1be2b609ef3491a1a79991bc19ba959a24ae5cad077433903d734205b55956cb',
      'final.json':'b229478089dbc89bbb3573e6d14b7ef5852edb28f56a657040b34c08117c231f'
    }.items():
        assert hashlib.sha256((bundle/file).read_bytes()).hexdigest()==expected,file
    locked=json.loads((bundle/'final.json').read_text())['best']['selected']
    assert (locked['name'],locked['t'])==('G0.25',.35)
    files=sorted((root/'Test').glob('*/*_ncct.nii.gz'))
    y=np.array([int(f.parent.name=='CVST') for f in files])
    assert len(files)==len(set(f.resolve() for f in files))==202 and y.sum()==52
    assert all(f.parent.name in ['CVST','PICH'] and f.with_name(f.name.replace('.nii','-roi.nii')).is_file() for f in files)
    out=root/'v9_locked_test'
    out.mkdir(mode=0o700,exist_ok=False)
    values=[]
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK',4))) as pool, (out/'private.jsonl').open('x') as fp:
        for path,val in zip(files,pool.map(score,files),strict=True):
            assert 0<=val<=1
            print(json.dumps([path.parent.name,path.name,val]),file=fp,flush=True)
            values.append(val)
            if len(values)%40==0:print(len(values))
    p=np.array(values);h=p>=.35
    tn,fp,fn,tp=map(int,confusion_matrix(y,h,labels=[0,1]).ravel())
    fpr,tpr,_=roc_curve(y,p,drop_intermediate=True)
    diff=p[y==1,None]-p[y==0]
    auc=roc_auc_score(y,p)
    assert np.isclose(auc,(diff>0).mean()+.5*(diff==0).mean())
    assert np.isclose(auc,np.trapz(tpr,fpr))
    report=dict(model='G0.25',threshold=.35,n=len(y),tp=tp,tn=tn,fp=fp,fn=fn,
      accuracy=(tp+tn)/len(y),recall=tp/(tp+fn),specificity=tn/(tn+fp),precision=tp/(tp+fp),
      f1=2*tp/(2*tp+fp+fn),auc=auc,ap=average_precision_score(y,p),brier=brier_score_loss(y,p))
    print(report)
    report['roc_counts']=np.rint(np.c_[fpr*150,tpr*52]).astype(int).tolist()
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
