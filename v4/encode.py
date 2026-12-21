import os,json,sys
from pathlib import Path
import torch,numpy as np,nibabel as nib
import torch.nn.functional as F
from dinov3.hub.backbones import dinov3_vitb16
root=Path(os.environ['ICH_ROOT'])
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
def windows(x,size):
    x=torch.cat([((x-l)/(h-l)).clamp(0,1) for l,h in [(0,80),(20,100),(-20,180)]],1)
    x=F.interpolate(x,size,mode='bilinear',align_corners=False,antialias=True)
    return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
class Cases:
    def __len__(self):return len(rows)
    def __getitem__(self,i):
        r=rows[i];path=root/r['split']/r['label']/r['case']
        def read(p):return nib.as_closest_canonical(nib.load(p)).get_fdata(dtype=np.float32)
        x=read(path);m=read(str(path).replace('.nii','-roi.nii'))>0
        n=m.sum((0,1));idx=np.argsort(-n)[:3];idx=idx[n[idx]>0]
        radius=np.maximum(1,np.rint(50/np.array(r['spacing'][:2])).astype(int))
        crops=[];masks=[]
        for z in idx:
            c=np.rint(np.argwhere(m[:,:,z]).mean(0)).astype(int)
            sl=tuple(slice(i,i+2*j) for i,j in zip(c,radius))
            for a,l in [(x,crops),(m,masks)]:
                l.append(np.pad(a[:,:,z],[(j,j) for j in radius])[sl].T[::-1])
        loc=windows(torch.tensor(np.stack(crops))[:,None],224)
        roi=F.adaptive_avg_pool2d(torch.tensor(np.stack(masks))[:,None].float(),14).flatten(1)
        w,id4=roi.topk(4,1)
        w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
        vol=torch.tensor(x.transpose(2,1,0).copy()).flip(1)[:,None]
        glob=torch.stack([windows(v,160).mean(0) for v in torch.tensor_split(vol,min(len(vol),6))])
        return loc,glob,id4,w
@torch.inference_mode()
def main():
    gpu=sys.argv[1]=='gpu'
    torch.set_num_threads(1 if gpu else 8)
    device='cuda' if gpu else 'cpu'
    ck=Path.home()/'.cache/torch/hub/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
    net=dinov3_vitb16(pretrained=False)
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    net.eval().to(device)
    assert not net.untie_cls_and_patch_norms
    last=net.blocks[-1];buf={}
    def hook(mod,args):buf['h']=args[0]
    last.mlp.fc2.register_forward_pre_hook(hook)
    H=torch.zeros(len(rows),21,3072);Z=torch.zeros(len(rows),21,768);W=torch.zeros(len(rows),21)
    diff=0
    for i,(l,g,idx,w) in enumerate(torch.utils.data.DataLoader(Cases(),batch_size=None,num_workers=1 if gpu else 2)):
        for j,x in enumerate([l,g]):
            y=net.forward_features(x.to(device));z=y['x_prenorm']
            h=buf['h'].reshape(*z.shape[:2],-1)
            assert h.shape[-1]==3072
            ids=torch.zeros(len(x),1,dtype=torch.long)
            if j==0:ids=torch.cat([ids,idx+1+net.n_storage_tokens],1)
            q=torch.arange(len(x))[:,None]
            sel=z[q,ids];raw=h[q,ids]
            ref=torch.cat([y['x_norm_clstoken'][:,None],y['x_norm_patchtokens']],1)
            ref=ref[q,torch.where(ids>0,ids-net.n_storage_tokens,ids)]
            assert torch.isfinite(sel).all() and torch.isfinite(raw).all(), (i,j)
            diff=max(diff,float((net.norm(sel)-ref).abs().max()))
            start=15 if j else 0
            sl=slice(start,start+ids.numel())
            H[i,sl]=raw.flatten(0,1).cpu();Z[i,sl]=sel.flatten(0,1).cpu()
            W[i,sl]=1/len(x) if j else torch.cat([torch.ones(len(x),1),w],1).flatten()/len(x)/2
        if i%25==0:print(i,'maxerr',diff,flush=True)
    assert diff<1e-4 and torch.isfinite(H).all() and torch.isfinite(Z).all()
    print('empty local crops',int((W[:,:15].sum(1)<.99).sum()))
    torch.save(dict(h=H,z=Z,w=W,gamma=last.ls2.gamma.cpu(),scale=net.norm.weight.cpu(),bias=net.norm.bias.cpu(),
        eps=net.norm.eps,ids=[r['digest'] for r in rows]),root/('views_'+os.environ['SLURM_JOB_ID']+'.pt'))
    print('encoded',device,diff)
if __name__=='__main__':main()

