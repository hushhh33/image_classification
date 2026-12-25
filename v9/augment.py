from core import load,features
from pathlib import Path
import os,numpy as np,scipy.ndimage as nd,json
from concurrent.futures import ProcessPoolExecutor
root=Path(os.environ['ICH_ROOT'])
def one(path):
    path,x,m,s=load(path)
    assert path.parts[-3]=='Train'
    p=np.argwhere(m)
    pad=np.ceil(5/s).astype(int)
    box=tuple(slice(max(0,a-r),b+r+1) for a,b,r in zip(p.min(0),p.max(0),pad))
    roi=m[box]
    i,j=np.mgrid[-pad[0]:pad[0]+1,-pad[1]:pad[1]+1]
    disk=(((i*s[0])**2+(j*s[1])**2)<=1)[:,:,None]
    data=[features(path,x,m,s)]
    empty=[]
    for op in [nd.binary_erosion,nd.binary_dilation,nd.binary_opening,nd.binary_closing,None]:
        v=op(roi,disk) if op else nd.shift(roi,(round(2/s[0]),0,0),order=0)
        empty.append(not v.any())
        mask=np.zeros_like(m);mask[box]=v
        data.append(features(path,x,mask,s) if v.any() else data[0])
    return data,empty

if __name__=='__main__':
    files=sorted((root/'Train').glob('*/*_ncct.nii.gz'))
    assert len(files)==200
    out=root/('run_'+os.environ['SLURM_JOB_ID']);out.mkdir()
    with ProcessPoolExecutor(int(os.environ['SLURM_CPUS_PER_TASK'])) as pool, open(out/'train.jsonl','w') as f:
        for i,item in enumerate(pool.map(one,files)):
            print(json.dumps(item,allow_nan=False),file=f,flush=True)
            if i%20==19:print(i+1,flush=True)
