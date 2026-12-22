"""Frozen visual path of BrainCT-CLIP. See v5/README.md for release, checksum and deviations."""
import os,json,sys,math
from pathlib import Path
import torch,numpy as np,nibabel as nib,timm
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from scipy.ndimage import distance_transform_edt,binary_fill_holes,binary_closing
root=Path(os.environ['ICH_ROOT'])
rows=list(map(json.loads,(root/'features.jsonl').read_text().splitlines()))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        params={}
        for i in range(8):params.update(load_file(str(root/'v5'/f'vision{i}.safetensors')))
        def load(module,prefix):
            module.load_state_dict({k[len(prefix):]:params.pop(k) for k in list(params) if k.startswith(prefix)},strict=True)
            return module
        self.trunk=load(timm.create_model('vit_base_patch16_224',pretrained=False,num_classes=0),'model.visual.trunk.')
        self.proj=load(nn.Linear(768,512,bias=False),'model.visual.head.proj.')
        self.win=load(nn.Conv2d(1,3,1),'windowing_layer.0.conv_layer.')
        self.register_buffer('cls',params.pop('feature_aggregator.cls_token'))
        self.inter=load(nn.TransformerEncoder(nn.TransformerEncoderLayer(512,8,2048,batch_first=True,norm_first=True),6,enable_nested_tensor=False),'feature_aggregator.transformer_encoder.')
        assert not params,params.keys()
        self.register_buffer('mean',torch.tensor([.48145466,.4578275,.40821073])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.26862954,.26130258,.27577711])[None,:,None,None])
        pe=torch.zeros(32,512)
        ang=torch.arange(32)[:,None]*torch.exp(torch.arange(0,512,2)*(-math.log(10000)/512))
        pe[:,::2]=ang.sin();pe[:,1::2]=ang.cos()
        self.register_buffer('pe',pe)
    def forward(self,x,w):
        im=(self.win(x).sigmoid()-self.mean)/self.std
        tokens=torch.cat([self.trunk.forward_features(t) for t in im.split(16)])
        slices=F.normalize(self.proj(tokens[:,0]),dim=-1)
        h=self.inter(torch.cat([self.cls,(slices+self.pe[:len(x)])[None]],1))[0]
        pooled=w@tokens[:,1:]
        return h[0],h[1:],pooled

class Dataset:
    def __len__(self):return len(rows)
    def __getitem__(self,i):
        r=rows[i];path=root/r['split']/r['label']/r['case']
        def read(p):
            a=nib.as_closest_canonical(nib.load(p))
            return torch.from_numpy(a.get_fdata(dtype=np.float32).transpose(2,1,0).copy()).flip(1)
        x=read(path).clamp_(-1000,3072);m=(read(str(path).replace('.nii','-roi.nii'))>0).float()
        shape=np.maximum(1,np.rint(np.array(x.shape)*np.array(r['spacing'][::-1])/[5,.4,.4]).astype(int))
        # Area interpolation of masks preserves small lesions after spatial downsampling.
        def resize(a):
            b=F.interpolate(a[None,None],size=tuple(shape),mode='trilinear',align_corners=False)[0,0]
            side=min(b.shape[-2:]);top,left=[(j-side)//2 for j in b.shape[-2:]]
            return F.interpolate(b[:,None,top:top+side,left:left+side],224,mode='bilinear',align_corners=False,antialias=True)
        orig=m
        m=resize(m);x=resize(x).trunc()
        if m.sum()==0:
            z=int(orig.sum((1,2)).argmax())
            m[min(len(m)-1,int((z+.5)*len(m)/len(orig)))]=F.interpolate(orig[z:z+1,None],224,mode='area')[0]
        area=m.sum((1,2,3));ids=np.rint(np.linspace(0,len(m)-1,min(32,len(m)))).astype(int)
        peak=int(area.argmax())
        if peak not in ids:ids[np.argmin(abs(ids-peak))]=peak
        m=m[ids];x=x[ids];area=area[ids]
        roi=F.avg_pool2d(m,16).flatten(1);hit=(roi>0).float().view(-1,1,14,14)
        ring=(F.max_pool2d(hit,3,1,1)-hit).flatten(1)
        mirror=torch.zeros_like(m);rim=torch.zeros_like(m)
        for j,img in enumerate(x[:,0].numpy()):
            skull=img>200
            yy,xx=np.where(skull)
            if len(xx)<60:continue
            mid=sum(np.percentile(xx,[1,99]))
            jj=np.rint(mid-np.arange(224)).astype(int)
            ok=(jj>=0)&(jj<224)
            mirror[j,0][:,ok]=m[j,0][:,jj[ok]]
            d=distance_transform_edt(~skull)*(.4*min(shape[1:])/224)
            inside=binary_fill_holes(binary_closing(skull,iterations=3))
            rim[j,0]=torch.from_numpy(inside&(d>=2)&(d<=12)&(img>5)&(img<100))
        def flat(a):return F.avg_pool2d(a*(m==0),16).flatten(1)
        raw=torch.stack([roi,ring,flat(mirror),flat(rim)],1)
        w=raw/raw.sum(-1,keepdim=True).clamp_min(1e-12)
        assert area.sum()>0 and torch.isfinite(x).all()
        return x,w,area,raw.sum(-1)>0


from concurrent.futures import ProcessPoolExecutor
def init():
    torch.set_num_threads(3)
@torch.inference_mode()
def one(i):
    x,w,area,mask=Dataset()[i]
    g,h,p=model(x.to(dev),w.to(dev))
    assert all(torch.isfinite(v).all() for v in (g,h,p))
    return g.cpu(),h.cpu(),p.cpu(),area,mask,rows[i]['digest']
def main():
    global model,dev
    dev=sys.argv[1]
    torch.set_num_threads(1)
    model=Encoder().eval().to(dev)
    print('strict load OK',dev,torch.__version__,timm.__version__)
    result=[]
    with ProcessPoolExecutor(4,initializer=init) as pool:
        outputs=pool.map(one,range(len(rows))) if dev=='cpu' else map(one,range(len(rows)))
        for i,row in enumerate(outputs):
            result.append(row)
            if i%20==0:print(i,flush=True)
    assert len(result)==402
    torch.save(result,root/'v5'/('volume_'+os.environ['SLURM_JOB_ID']+'.pt'))
    print('complete',len(result))
if __name__=='__main__':main()
