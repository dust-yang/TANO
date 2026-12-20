import numpy as np
import torch
from data import ds
from timesiam import TimeSiam

class CandidateTimeSiam(TimeSiam):
    def forward(self,x):
        b=len(x); l=ds.MAX_LAG+1; t=ds.WINDOW; n=self.lineages+1
        xs=x[:,0].unfold(-1,t,1).flip(1); ys=x[:,1,ds.MAX_LAG:].unsqueeze(1).expand_as(xs)
        z=torch.stack((xs,ys,torch.ones_like(xs)),2).reshape(b*l,3,t)
        ids=torch.arange(n,device=x.device).repeat_interleave(b*l)
        h=self.encode(z.repeat(n,1,1),ids).reshape(n,b*l,-1,t).mean(0)
        return self.head(h.mean(-1)).reshape(b,l)
def model(): return CandidateTimeSiam(16,.1,3)
def ul_norm(records):
    return [[float(a.mean()),float(a.std())] for a in [np.concatenate([getattr(r,c)[ds.MAX_LAG:] for r in records]) for c in ('x','y')]]
def pairs(records,rng,b,norm):
    records=[r for r in records if len(r.x)>=ds.MAX_LAG+ds.WINDOW+1]
    past=[]; curr=[]; ids=[]
    for _ in range(b):
        r=records[int(rng.integers(len(records)))]; t=ds.WINDOW
        s=int(rng.integers(ds.MAX_LAG+1,len(r.x)-t+1)); d=int(rng.integers(1,min(3*t,s-ds.MAX_LAG)+1))
        for out,start in ((past,s-d),(curr,s)):
            out.append(np.stack(((r.x[start:start+t]-norm[0][0])/max(norm[0][1],1e-6),(r.y[start:start+t]-norm[1][0])/max(norm[1][1],1e-6),np.ones(t,np.float32))))
        ids.append((d-1)//t+1)
    return np.stack(past),np.stack(curr),np.array(ids)
def mask(x,g):
    t=x.shape[-1]; n=round(t*.25); starts=torch.randint(t-n+1,(len(x),2,1),device=x.device,generator=g); p=torch.arange(t,device=x.device)[None,None,:]; m=(p>=starts)&(p<starts+n)
    z=x.clone(); z[:,:2]=z[:,:2].masked_fill(m,0); return z,m
