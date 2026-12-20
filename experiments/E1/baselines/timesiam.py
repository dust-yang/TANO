import torch
from torch import nn
from model import Block

class TimeSiam(nn.Module):
    def __init__(self,width=16,dropout=.1,lineages=3):
        super().__init__(); self.lineages=lineages
        self.embed=nn.Conv1d(3,width,1)
        self.lineage=nn.Parameter(torch.empty(lineages+1,width)); nn.init.normal_(self.lineage,std=.02)
        self.encoder=nn.Sequential(*(Block(width,width,2**i,dropout) for i in range(5)))
        self.cross=nn.MultiheadAttention(width,8,dropout=dropout,batch_first=True)
        self.attn=nn.MultiheadAttention(width,8,dropout=dropout,batch_first=True)
        self.ffn=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(4*width,width))
        self.norms=nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.project=nn.Linear(width,2); self.head=nn.Linear(width,1)
    def encode(self,x,l): return self.encoder(self.embed(x)+self.lineage[l].unsqueeze(-1))
    def reconstruct(self,p,u,l):
        hp=self.encode(p,l).transpose(1,2); hc=self.encode(u,torch.zeros_like(l)).transpose(1,2)
        h=self.norms[0](hc+self.cross(hc,hp,hp,need_weights=False)[0]); h=self.norms[1](h+self.attn(h,h,h,need_weights=False)[0]); h=self.norms[2](h+self.ffn(h)); return self.project(h).transpose(1,2)
    def forward(self,x):
        b=len(x); n=self.lineages+1; ids=torch.arange(n,device=x.device).repeat_interleave(b)
        h=self.encode(x.repeat(n,1,1),ids).reshape(n,b,-1,x.shape[-1]).mean(0); mask=x[:,2:3]
        return self.head((h*mask).sum(-1)/mask.sum(-1).clamp_min(1)).squeeze(-1)
    def finetune_parameters(self):
        self.requires_grad_(False)
        for m in (self.embed,self.encoder,self.head): m.requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]

def reconstruction_loss(pred,x):
    valid=torch.stack([torch.ones_like(x[:,2]),x[:,2]],1)
    return ((pred-x[:,:2]).square()*valid).sum()/valid.sum()
