import copy
import torch

def augment(x,noise,scale,generator):
    z=x.clone(); a=1+scale*torch.randn((len(x),2,1),device=x.device,generator=generator)
    z[:,:2]=z[:,:2]*a+noise*torch.randn(z[:,:2].shape,device=x.device,generator=generator)
    z[:,1]*=z[:,2]; return z

def make_teacher(student): return copy.deepcopy(student).requires_grad_(False)

@torch.no_grad()
def update_teacher(student,teacher,step,decay,fast=False):
    alpha=min(decay,1-1/(step+1))
    ema_parameters(student,teacher,1-alpha,fast)

@torch.no_grad()
def ema_parameters(student,teacher,weight,fast=False):
    if fast:
        torch._foreach_lerp_(list(teacher.parameters()),list(student.parameters()),weight)
    else:
        for target,source in zip(teacher.parameters(),student.parameters()): target.lerp_(source,weight)

