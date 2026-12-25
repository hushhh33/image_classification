import os,json,hashlib
from pathlib import Path
import numpy as np
import scipy.ndimage as nd
from concurrent.futures import ProcessPoolExecutor
from core import load
def read_rows(root):
    data=[json.loads(l)[0] for l in (root/'run_113204/train.jsonl').read_text().splitlines()]
    assert len(data)==200 and len({r[0]['digest'] for r in data})==200
    assert all(t['split']=='Train' and t['label'] in ['CVST','PICH'] and Path(t['case']).name==t['case'] and t['digest']==r[0]['digest'] for r in data for t in r)
    return data
def sample(path):
    _,x,m,s=load(path)
    digest=hashlib.sha256(x.tobytes()).hexdigest()
    ijk=np.argwhere(m);c=ijk.mean(0)
    lo,hi=ijk[:,2].min(),ijk[:,2].max()
    # Full lesion span plus context, in native slice order.
    zz=np.linspace(max(0,lo-1),min(x.shape[2]-1,hi+1),8)
    local=[]
    for side in (64,128):
        grid=np.meshgrid(*[c[j]+(np.arange(48)-23.5)*side/(48*s[j]) for j in [0,1]],zz,indexing='ij')
        ct=nd.map_coordinates(x,grid,order=1,cval=-50).transpose(2,0,1)
        roi=nd.map_coordinates(m.astype('f'),grid,order=1).transpose(2,0,1)
        ct=np.clip(ct/100,0,1).reshape(8,24,2,24,2).mean((2,4))
        roi=roi.reshape(8,24,2,24,2).max((2,4))
        local.append(np.stack([ct,roi]))
    # RAS: the negative second axis points posteriorly.
    whole=[];priors=[]
    for z in range(x.shape[2]):
        im=x[:,:,z];bones=np.argwhere(im>200)
        if len(bones)<100:bones=np.argwhere(im>-50)
        if len(bones)<100:bounds=np.array([[0,0],np.array(im.shape)-1])
        else:bounds=np.percentile(bones,[1,99],axis=0)
        center=bounds.mean(0);half=np.maximum(1,np.ptp(bounds,axis=0)/2)
        a,b=np.meshgrid(*[(np.arange(96)-47.5)/48*1.12]*2,indexing='ij')
        coords=[center[0]+a*half[0],center[1]+b*half[1]]
        hu=nd.map_coordinates(im,coords,order=1,cval=-100)
        lesion=nd.map_coordinates(m[:,:,z],coords,order=0)
        whole.append(np.stack([np.clip(hu/100,0,1).reshape(24,4,24,4).mean((1,3)),lesion.reshape(24,4,24,4).max((1,3))]))
        valid=(hu>=15)&(hu<=100)&(~lesion)
        r=np.hypot(a,b);top=(z+.5)/x.shape[2]>.65
        v=[]
        for sign in [-1,1]:
            post=b*sign
            bands=[(abs(a)<.16)&(post>.55),(abs(a)<.13)&(post>0)&top,
                   (abs(a)>.25)&(abs(a)<.82)&(post>.35)]
            feat=[]
            for band in bands:
                vals=hu[valid&band&(r>.58)&(r<.96)]
                feat.extend([vals.mean()/100,np.percentile(vals,90)/100,(vals>60).mean(),1] if len(vals)>=3 else [0,0,0,0])
            v.append(feat)
        priors.append(v)
    def bins(arr):
        arr=np.asarray(arr)
        return np.stack([arr[idx].mean(0) for idx in np.array_split(np.arange(len(arr)),8)]) if len(arr)>=8 else arr[np.rint(np.linspace(0,len(arr)-1,8)).astype(int)]
    small,wide=local
    return np.stack([small,wide,bins(whole).transpose(1,0,2,3)]).astype('f'),bins(priors).transpose(1,0,2).astype('f'),digest,x.shape[2]
def worker(arg):
    root,r=arg
    item=sample(root/'Train'/r['label']/r['case'])
    assert item[2]==r['digest']
    return item
def prepare(root,out,workers):
    data=read_rows(root)
    with ProcessPoolExecutor(workers) as pool:
        result=[]
        for item in pool.map(worker,[(root,r[0]) for r in data]):
            result.append(item)
            if len(result)%20==0:print(len(result),flush=True)
    x,p,ids,n=map(np.array,zip(*result))
    assert np.isfinite(x).all() and np.isfinite(p).all()
    print('empty masks',(x[:,:,1].sum((2,3,4))==0).sum(0),'single',sum(n==1),'prior coverage',p[:,:,:,3::4].mean((0,2)))
    np.savez(out/'volumes.npz',x=x,p=p,ids=ids,n=n)
if __name__=='__main__':
    root=Path(os.environ['ICH_ROOT']);out=root/('run_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    prepare(root,out,int(os.environ.get('SLURM_CPUS_PER_TASK',4)))
