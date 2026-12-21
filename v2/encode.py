import sys,json,os
from pathlib import Path
import torch,numpy as np,nibabel as nib
from torch.nn import functional as F
from dinov3.hub.backbones import dinov3_vitb16
root=Path(os.environ.get('ICH_ROOT', str(Path.home() / 'ich_course')))
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
class Cases:
    def __len__(self):return len(rows)
    def __getitem__(self,i):
        r=rows[i]
        path=root/r['split']/r['label']/r['case']
        def read(p):return nib.as_closest_canonical(nib.load(p)).get_fdata(dtype=np.float32)
        m=read(str(path).replace('.nii','-roi.nii'))>0
        n=m.sum((0,1)); idx=np.argsort(-n)[:5]; idx=idx[n[idx]>0]
        x=torch.from_numpy(read(path)[:,:,idx].transpose(2,1,0).copy()).flip(1)[:,None]
        a=torch.from_numpy(m[:,:,idx].transpose(2,1,0).copy()).flip(1)[:,None].float()
        roi=F.adaptive_avg_pool2d(a,14)
        ring=F.max_pool2d((roi>0).float(),3,1,1)*(roi==0)
        x=torch.cat([((x-l)/(h-l)).clamp(0,1) for l,h in [(0,80),(20,100),(-20,180)]],1)
        x=F.interpolate(x,224,mode='bilinear',align_corners=False,antialias=True)
        return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None],roi.flatten(1),ring.flatten(1)

@torch.inference_mode()
def main():
    torch.set_num_threads(8)
    ck=Path.home()/'.cache/torch/hub/checkpoints/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth'
    net=dinov3_vitb16(pretrained=False)
    net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True),strict=True)
    net.eval()
    result=torch.zeros(len(rows),5,3,768)
    valid=torch.zeros(len(rows),5,dtype=torch.bool)
    for i,(x,a,b) in enumerate(torch.utils.data.DataLoader(Cases(),batch_size=None,num_workers=2)):
        y=net.forward_features(x)
        tok=y['x_norm_patchtokens']
        def pool(w):return (tok*w.unsqueeze(-1)).sum(1)/w.sum(1,keepdim=True).clamp_min(1e-8)
        loc=pool(a)
        result[i,:len(x)]=torch.stack([y['x_norm_clstoken'],loc,loc-pool(b)],1)
        valid[i,:len(x)]=True
        if i%25==0:print(i,flush=True)
    assert torch.isfinite(result).all() and valid.any(1).all()
    torch.save((result,valid,[r['digest'] for r in rows]),root/('dino_'+os.environ['SLURM_JOB_ID']+'.pt'))
    print('done',valid.sum())
if __name__=='__main__':main()

