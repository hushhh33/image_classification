import os,json,sys
from pathlib import Path
import torch,numpy as np,scipy.ndimage as nd
from torch import nn
import torch.nn.functional as F
from dinov3.hub.backbones import dinov3_vitb16
from core import load
import hashlib
root=Path(os.environ['ICH_ROOT'])
out=root/('run_'+os.environ['SLURM_JOB_ID'])
data=[json.loads(l)[0] for l in (root/'run_113204/train.jsonl').read_text().splitlines()]
rows=[r[0] for r in data]
assert len(rows)==200 and all(t['split']=='Train' and t['label'] in ['CVST','PICH'] and Path(t['case']).name==t['case'] for r in data for t in r)
def network():
    ck=Path.home()/'.cache/torch/hub/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
    net=dinov3_vitb16(pretrained=False)
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    return net.requires_grad_(False).eval().cuda()
def one(r):
    _,x,m,s=load(root/'Train'/r['label']/r['case'])
    assert hashlib.sha256(x.tobytes()).hexdigest()==r['digest']
    z=m.sum((0,1)).argmax()
    x=x[:,:,z];m=m[:,:,z];s=s[:2]
    bone=x>200
    pts=np.argwhere(bone if bone.sum()>100 else x>-50)
    center=np.percentile(pts,[1,99],axis=0).mean(0)
    def warp(x,ang,off,n,order):
        t=np.deg2rad(ang);c=np.cos(t);h=np.sin(t)
        R=np.array([[c,-h],[h,c]])/s[:,None]
        A=R*(256/n)
        return nd.affine_transform(x,A,center+R[:,0]*off-A.sum(1)*(n-1)/2,output_shape=(n,n),order=order,cval=0)
    sk=nd.gaussian_filter(bone.astype('f'),1.5/s)
    def score(a,b):
        z=warp(sk,a,b,96,1)
        return float((z*z[::-1]).sum()/max(1e-6,(z*z).sum()))
    def best(aa,bb):
        return max(((score(a,b),a,b) for a in aa for b in bb),key=lambda q:(q[0],-abs(q[1]),-abs(q[2])))
    _,a,b=best(range(-15,16,3),range(-8,9,2))
    sc,a,b=best(range(a-2,a+3),range(b-1,b+2))
    images=[];weights=[];qc=[score(0,0),sc,a,b]
    for angle,offset in [(0,0),(a,b)]:
        img=warp(x,angle,offset,256,1).T[::-1].copy()
        mask=warp(m,angle,offset,256,0).T[::-1].copy()
        assert mask.sum()>0
        qc.append(float(mask.sum()/(m.sum()*s.prod())))
        weights.append(mask.reshape(8,32,8,32).sum((1,3))/mask.sum())
        images.append(img)
    return torch.tensor(np.stack(images)),torch.tensor(np.stack(weights)).float(),torch.tensor(qc)
class Cases:
    def __len__(self):return len(rows)
    def __getitem__(self,i):return one(rows[i])
def pool(net,z,w):
    z=net.norm(z)
    q=z[:,1+net.n_storage_tokens:]
    def avg(v):return (q*v.flatten(1).unsqueeze(-1)).sum(1)
    r=avg(w)
    return torch.stack([.5*(z[:,0]+r),r-avg(w.flip(-1))],1)
@torch.no_grad()
def encode():
    out.mkdir()
    net=network();print(torch.cuda.get_device_name())
    packed=[]
    for i,(x,w,qc) in enumerate(torch.utils.data.DataLoader(Cases(),batch_size=10,num_workers=3)):
        x=x.flatten(0,1).cuda();wf=w.flatten(0,1).cuda()
        x=torch.stack([((x-l)/(h-l)).clamp(0,1) for l,h in [(0,80),(20,100),(-20,180)]],1)
        x=F.interpolate(x,128,mode='bilinear',align_corners=False,antialias=True)
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        z,(h,k)=net.prepare_tokens_with_masks(x)
        rope=net.rope_embed(H=h,W=k)
        feats=[]
        for j,block in enumerate(net.blocks,1):
            z=block(z,rope)
            if j in (4,8,12):feats.append(pool(net,z,wf))
            if j==10:cache=z[1::2].clone()
        if i==0:
            err=(net.forward_features(x)['x_prenorm']-z).abs().max().item()
            print('reference error',err);assert err<.001
        packed.append((torch.stack(feats,1).unflatten(0,(-1,2)).cpu(),cache.cpu(),w[:,1],qc))
        print('encoded',10*(i+1))
    arrays=[torch.cat(v) for v in zip(*packed)]
    assert all(t.isfinite().all() for t in arrays)
    torch.save((*arrays,[r['digest'] for r in rows]),out/'views.pt')
    print('QC',arrays[-1].median(0).values,arrays[-1].amin(0),arrays[-1].amax(0))
if __name__=='__main__':encode()
