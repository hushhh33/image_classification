import torch
from torch import nn

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(
            nn.Conv3d(2,8,(3,5,5),stride=(1,4,4),padding=(1,2,2)),
            nn.GroupNorm(2,8),nn.GELU(),
            nn.Conv3d(8,16,3,stride=(1,2,2),padding=1),
            nn.GroupNorm(4,16),nn.GELU())
    def forward(self,x):
        return self.layers(x).mean((-1,-2)).transpose(1,2)

class Joint(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.local=Encoder()
        self.brain=Encoder()
        self.region=nn.Linear(12,16)
        self.pos=nn.Parameter(torch.randn(1,8,16)*.02)
        self.att=nn.MultiheadAttention(16,2,batch_first=True)
        self.head=nn.Sequential(nn.Linear(48,16),nn.LayerNorm(16),nn.GELU(),nn.Linear(16,1))
    def forward(self,x,p):
        q=self.local(x[:,0])
        z=torch.zeros_like(q)
        w=self.local(x[:,1]) if self.mode!='L' else z
        ctx=z
        if self.mode not in ('L','M'):
            ctx=self.brain(x[:,2])
            if self.mode in ('V','AV','AF'):
                ctx=ctx+self.region(p[:,int(self.mode=='AF')])
            if self.mode.startswith('A'):
                ctx=self.att((q+w)*.5+self.pos,ctx+self.pos,ctx,need_weights=False)[0]
        return self.head(torch.cat([q,w,ctx],-1).mean(1)).flatten()
