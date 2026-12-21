from pathlib import Path
import numpy as np, nibabel as nib, scipy.ndimage as nd
from scipy.spatial import cKDTree
import hashlib, json, sys, os
from concurrent.futures import ProcessPoolExecutor

def features(path):
    a = nib.load(path)
    b = nib.load(str(path).replace('.nii','-roi.nii'))
    if a.shape != b.shape or not np.allclose(a.affine,b.affine,atol=.01):
        raise ValueError(f'grid mismatch {path}')
    a,b = map(nib.as_closest_canonical,(a,b))
    x = a.get_fdata(dtype=np.float32)
    m = b.get_fdata(dtype=np.float32)
    assert x.ndim==3 and np.isfinite(x).all() and np.isfinite(m).all()
    m = m>0
    s = np.asarray(a.header.get_zooms(),float)
    p = np.argwhere(m)
    if not len(p): raise ValueError(f'empty {path}')
    row = dict(split=path.parts[-3],label=path.parts[-2],case=path.name,
               digest=hashlib.sha256(x.tobytes()).hexdigest(),spacing=s.tolist(),
               dims=list(x.shape),limits=[float(x.min()),float(x.max())])
    def add(group,**kw):
        row.update({group+'_'+k:float(v) for k,v in kw.items()})
    def stats(group,v):
        q=np.percentile(v,[5,25,50,75,95])
        add(group,mean=v.mean(),sd=v.std(),low=q[0],median=q[2],high=q[4],
            iqr=q[3]-q[1],dark=(v<30).mean(),bright=(v>60).mean())
    def crop(mask):
        return tuple(slice(max(0,l-1),h+2) for l,h in zip(p.min(0),p.max(0)))
    mask=m[crop(m)]
    lab,n=nd.label(mask,np.ones((3,3,3)))
    sizes=np.sort(np.bincount(lab.ravel())[1:])[::-1]
    vol=len(p)*s.prod()
    area=sum(np.count_nonzero(np.diff(np.pad(mask,1),axis=i))*s.prod()/s[i] for i in range(3))
    eig=np.linalg.eigvalsh(np.cov((p*s).T)+np.diag(s*s/12))
    axes=(np.ptp(p,axis=0)+1)*s
    add('shape',ml=vol/1000,components=(sizes*s.prod()>100).sum(),dominance=sizes[0]/len(p),
        compact=vol**(2/3)/area,fill=vol/axes.prod(),flat=eig[0]/eig[2],
        elong=eig[1]/eig[2],span=np.linalg.norm(axes),height=axes[2])
    v=x[m].clip(-10,110)
    stats('core',v)
    ring=[]; outer=[]; mirror=[]; loc=[]; texture=[]
    bone=x>200
    counts=bone.sum((0,1))*s[0]*s[1]
    valid=np.where(counts>500)[0]
    ztop=valid[-1] if len(valid) else x.shape[2]-1
    for z in np.unique(p[:,2]):
        img=x[:,:,z]; roi=m[:,:,z]
        i,j=np.where(roi)
        u,w=np.where(bone[:,:,z])
        if len(u)<100:
            u,w=np.where(img>-50)
        lo,hi=np.percentile([u,w],[1,99],axis=1)
        center=(hi+lo)/2
        rel=(np.c_[i,j]-center)/np.maximum((hi-lo)/2,1)
        dist=cKDTree(np.c_[u,w]*s[:2]).query(np.c_[i,j]*s[:2])[0]
        loc.append(np.c_[abs(rel[:,0]),rel[:,1],np.linalg.norm(rel,axis=1),dist,(ztop-z)*s[2]*np.ones(len(i))])
        ii=np.clip(np.rint(2*center[0]-i).astype(int),0,len(img)-1)
        mirror.extend(img[ii,j][~roi[ii,j]])
        margin=np.ceil(12/s[:2]).astype(int)
        sl=tuple(slice(max(0,k.min()-r),k.max()+r+1) for k,r in zip([i,j],margin))
        a2=img[sl]; r2=roi[sl]
        d=nd.distance_transform_edt(~r2,sampling=s[:2])
        ok=(a2>5)&(a2<90)
        ring.extend(a2[ok&(d>0)&(d<=4)])
        outer.extend(a2[ok&(d>4)&(d<=12)])
        smooth=nd.gaussian_filter(a2.clip(0,100),1/s[:2])
        texture.extend(abs(a2.clip(0,100)-smooth)[r2])
    for name,arr in zip(['lateral','ap','radius','bone','depth'],np.concatenate(loc).T):
        for key,val in zip(['q10','median','q90'],np.percentile(arr,[10,50,90])):
            add('position',**{name+key:val})
    add('core',residual=np.mean(texture),rough=np.percentile(texture,90))
    mirror=np.asarray(mirror)
    for name,arr in [('inner',ring),('outer',outer),('mirror',mirror[(mirror>5)&(mirror<90)])]:
        arr=np.asarray(arr if len(arr) else [35.])
        stats('context'+name,arr)
        add('context'+name,contrast=np.median(v)-np.median(arr))
    add('context',gradient=row['contextinner_median']-row['contextouter_median'],
        asym=row['contextouter_median']-row['contextmirror_median'])
    return row

if __name__=='__main__':
    root=Path(sys.argv[1])
    files=sorted(root.glob('*/*/*_ncct.nii.gz'))
    assert len(files)==402
    with ProcessPoolExecutor(int(os.environ.get('SLURM_CPUS_PER_TASK',4))) as pool:
        with open(root/'features.tmp','w') as out:
            for i,row in enumerate(pool.map(features,files)):
                print(json.dumps(row,allow_nan=False),file=out,flush=True)
                if i%40==0: print(i,flush=True)
    (root/'features.tmp').replace(root/'features.jsonl')
