import torch
from torch.nn import functional as F

def rank_logits(a): return a[None,:,:]-a[:,None,:]
def rank_targets(y):
    t=(1+torch.sign(y[None,:]-y[:,None]))*.5
    return torch.stack((t,1-t),-1)
def soft_ce(logits,target): return -(F.log_softmax(logits,-1)*target).sum(-1)
