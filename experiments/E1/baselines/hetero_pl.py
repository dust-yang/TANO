import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

class UncertaintyLearner(nn.Module):
    def __init__(self,width=128):
        super().__init__(); self.net=nn.Sequential(nn.Linear(2,width),nn.ReLU(),nn.Linear(width,1))
        for m in self.modules():
            if isinstance(m,nn.Linear): nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
    def forward(self,pred,target):
        return self.net(torch.stack((pred-target,pred),dim=-1).detach()).squeeze(-1)

def adam_virtual(p,g,opt,state):
    d=opt.param_groups[0]; b1,b2=d['betas']; step=int(state.get('step',0))+1
    g=g+d['weight_decay']*p
    m=b1*state.get('exp_avg',torch.zeros_like(p)).detach().clone()+(1-b1)*g
    v=b2*state.get('exp_avg_sq',torch.zeros_like(p)).detach().clone()+(1-b2)*g.square()
    return p-d['lr']*(m/(1-b1**step))/((v/(1-b2**step)).clamp_min(1e-30).sqrt()+d['eps'])

def meta_step(net,unc,oh,ou,l,y,w,s,o,oy):
    with torch.no_grad(): hl,hw,hs,ho=net.features(torch.cat((l,w,s,o))).split((len(l),len(w),len(s),len(o)))
    params=tuple(p.detach().clone().requires_grad_() for p in net.head.parameters())
    r=net.read(hs,params); pseudo=net.read(hw,params).detach(); z=unc(r,pseudo)
    inner=F.mse_loss(net.read(hl,params),y)+10*(.5*torch.exp(-z)*(r-pseudo).square()).mean()
    grads=torch.autograd.grad(inner,params,create_graph=True)
    vp=[adam_virtual(p,g,oh,oh.state.get(real,{})) for p,g,real in zip(params,grads,net.head.parameters())]
    po=net.read(ho,vp); mse=F.mse_loss(po,oy); outer=mse-.1*unc(po,oy).mean()
    ps=tuple(unc.parameters()); indirect=torch.autograd.grad(mse,ps,retain_graph=True); grad=torch.autograd.grad(outer,ps)
    norm=lambda a:torch.linalg.vector_norm(torch.cat([g.detach().flatten() for g in a]))
    a,b=torch.stack((norm(indirect),norm(grad))).cpu().tolist(); assert np.isfinite([a,b]).all()
    ou.zero_grad(set_to_none=True)
    for p,g in zip(ps,grad):p.grad=g
    ou.step(); return a,b

