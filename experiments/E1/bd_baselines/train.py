import math
import time
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from data import ds, guard
from common import dl_data, ul_data, stat, checkpoint, restore, load, setup, dump
from candidate import CandidateTCN, CandidateRegression
from mean_teacher import augment, make_teacher, update_teacher, ema_parameters
from hetero_pl import UncertaintyLearner, meta_step
from ranking import rank_logits, rank_targets, soft_ce
from siamese import model as siam_model, ul_norm, pairs, mask
from timesiam import reconstruction_loss


def generators(seed, dev, offsets):
    return [torch.Generator(device=dev).manual_seed(seed+i) for i in offsets]


@torch.no_grad()
def predict(net, x, classification, batch=4):
    net.eval()
    p=torch.cat([net(z) for z in x.split(batch)])
    return p.argmax(-1).cpu().numpy() if classification else p.cpu().numpy()*net.scale+net.center


def host_stats(rows):
    return torch.stack([v for row in rows for v in row]).reshape(len(rows),-1).cpu().numpy()


def train(job, run):
    method=job['method']; seed=job['seed']; fold=job['fold']; limit=job['limit']
    dev=setup(seed,job['device'],job['threads']); start=time.perf_counter()
    guard('fit' if method=='timesiam_pre' else 'train',method not in ('tcn','timesiam_fine'))
    cfg={k:v for k,v in job.items() if k!='limit'}
    rng=np.random.default_rng(seed+50)
    if method=='timesiam_pre':
        records=ds.visible_records('ul_train_seen'); norm=ul_norm(records)
        net=siam_model().to(dev); opt=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.0001)
        gs=generators(seed,dev,[30]); rng=np.random.default_rng(seed+20)
        models={'net':net}; opts=[opt]
        history,extra=restore(run,cfg,models,opts,gs,rng,norm)
        for ep in range(len(history)+1,limit+1):
            net.train(); total=masked=0.; counts=np.zeros(4,dtype=int); stats=[]; sizes=[]
            n=sum(r.count for r in records) if not job['smoke'] else 32
            for i in range(0,n,32):
                b=min(32,n-i); p,u,l=pairs(records,rng,b,norm); counts+=np.bincount(l,minlength=4)
                p,u,l=[torch.tensor(v,device=dev) for v in (p,u,l)]; z,m=mask(u,gs[0]); pred=net.reconstruct(p,z,l)
                loss=reconstruction_loss(pred,u); masked_loss=(pred[m]-u[:,:2][m]).square().mean().detach()
                step(loss,[opt]); stats.append((loss.detach(),masked_loss)); sizes.append(b)
            for b,(a,m) in zip(sizes,host_stats(stats).tolist()):
                total+=b*a; masked+=b*m
            row=dict(epoch=ep,loss=total/n,masked_mse=masked/n,lineage1=int(counts[1]),lineage2=int(counts[2]),lineage3=int(counts[3]))
            history.append(row); checkpoint(run,cfg,models,opts,gs,rng,history,norm); print(row,flush=True)
    elif method=='timesiam_fine':
        pre=Path(job['pretrained']); ck=load(pre)
        if ck['config']['method']!='timesiam_pre' or ck['config']['seed']!=seed: raise ValueError('Wrong pretrained model')
        cfg['pre_sha']=hashlib.sha256(pre.read_bytes()).hexdigest(); norm=ck['norm']
        x,y,v,vy,norm=dl_data(fold,dev,norm); target=torch.tensor(y,dtype=torch.long,device=dev)
        net=siam_model().to(dev); net.load_state_dict(ck['models']['net']); opt=torch.optim.AdamW(net.finetune_parameters(),lr=job['lr'],weight_decay=.0001)
        gs=generators(seed,dev,[30]); rng=np.random.default_rng(seed+20); models={'net':net}; opts=[opt]
        history,extra=restore(run,cfg,models,opts,gs,rng,norm)
        for ep in range(len(history)+1,limit+1):
            net.train(); total=0.; stats=[]; sizes=[]
            for ix in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/4)):
                ix=torch.tensor(ix,device=dev); loss=F.cross_entropy(net(augment(x[ix],.02,.05,gs[0])),target[ix]); step(loss,[opt]); stats.append((loss.detach(),)); sizes.append(len(ix))
            for b,(a,) in zip(sizes,host_stats(stats).tolist()): total+=b*a
            row=report(net,x,y,v,vy,True,epoch=ep,loss=total/len(x)); history.append(row)
            checkpoint(run,cfg,models,opts,gs,rng,history,norm); print(row,flush=True)
    elif method in ('tcn','mt'):
        x,y,v,vy,norm=dl_data(fold,dev); target=torch.tensor(y,dtype=torch.long,device=dev)
        u=ul_data(norm,dev) if method=='mt' else None
        net=CandidateTCN(16,.1).to(dev); teacher=make_teacher(net) if method=='mt' else None
        opt=torch.optim.Adam(net.parameters(),lr=.003,betas=(.9,.99),eps=1e-8) if teacher is not None else torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        gs=generators(seed,dev,[10,20,30,40,50]); dlr,ulr,da,ua,ta=gs
        models={'net':net,**({'teacher':teacher} if teacher is not None else {})}; opts=[opt]
        history,extra=restore(run,cfg,models,opts,gs,rng,norm)
        first=history[-1]['update']+1 if history else 1
        for i in range(first,limit+1):
            net.train(); ix=torch.randperm(len(x),generator=dlr,device=dev)[:4]; z=augment(x[ix],.02,.05,da)
            if teacher is not None:
                teacher.train(); t=i-1; up=math.exp(-5*(1-min(t/160,1))**2); down=math.exp(-12.5*max(0,1-(job['horizon']-t)/100)**2)
                lr=.003*up*down; w=100*up; ema=.99 if t<160 else .999
                opt.param_groups[0].update(lr=lr,betas=(.9*down+.5*(1-down),ema))
                j=torch.randint(len(u),(4,),generator=ulr,device=dev); raw=torch.cat((x[ix],u[j])); p=net(torch.cat((z,augment(u[j],.02,.05,ua))))
                with torch.no_grad(): q=teacher(augment(raw,.02,.05,ta)).softmax(-1)
                sup=F.cross_entropy(p[:4],target[ix]); cons=F.mse_loss(p.softmax(-1),q); loss=sup+w*cons
            else:
                sup=F.cross_entropy(net(z),target[ix]); cons=sup.new_zeros(()); loss=sup; lr=.001; w=0.
            step(loss,[opt])
            if teacher is not None: update_teacher(net,teacher,i,ema,job.get('fast_ema',False))
            if i==1 or i%50==0 or i==limit:
                row=report(teacher if teacher is not None else net,x,y,v,vy,True,update=i,loss=loss.item(),supervised=sup.item(),consistency=cons.item(),weight=w,lr=lr)
                history.append(row); checkpoint(run,cfg,models,opts,gs,rng,history,norm); print(row,flush=True)
    else:
        x,y,v,vy,norm=dl_data(fold,dev); u=ul_data(norm,dev)
        hpl=method=='hpl'; center=float(y.mean() if hpl else y.min()); scale=float(y.std() if hpl else y.max()-y.min()); assert scale>0
        net=CandidateRegression(center,scale,.05 if hpl else .1,ranking=not hpl).to(dev)
        target=torch.tensor((y-center)/scale,dtype=torch.float32,device=dev)
        if hpl:
            unc=UncertaintyLearner(128).to(dev); of=torch.optim.Adam(net.encoder.parameters(),lr=.0001,weight_decay=.001); oh=torch.optim.Adam(net.head.parameters(),lr=.001,weight_decay=.001); ou=torch.optim.Adam(unc.parameters(),lr=.0001)
            opts=[of,oh,ou]; models={'net':net,'unc':unc}; gs=generators(seed,dev,[10,20,30,40,50,60]); dlr,ulr,outerr,da,ua,oa=gs; batch=4
        else:
            teacher=make_teacher(net); decay=[]; no_decay=[]
            for name,p in net.named_parameters(): (no_decay if p.ndim<=1 or name.endswith('.bias') else decay).append(p)
            opt=torch.optim.SGD([{'params':no_decay,'weight_decay':0.},{'params':decay,'weight_decay':.005}],lr=.01,momentum=.9,nesterov=True)
            opts=[opt]; models={'net':net,'teacher':teacher}; gs=generators(seed,dev,[10,20,30,40]); dlr,ulr,da,ua=gs; batch=28
        steps=1 if job['smoke'] else len(u)//batch
        history,extra=restore(run,cfg,models,opts,gs,rng,norm)
        for ep in range(len(history)+1,limit+1):
            if hpl:
                for opt,lr in ((of,.0001),(oh,.001),(ou,.0001)): opt.param_groups[0]['lr']=lr*.1**((ep-1)//10)
            else:
                for group in opt.param_groups: group['lr']=.01*.5**(int(ep>10)+int(ep>100))
            perm=torch.randperm(len(u),generator=ulr,device=dev); sums=np.zeros(5); selected=total=meta=0; stats=[]; masks=[]
            for i in range(steps):
                net.train(); ix=torch.randperm(len(x),generator=dlr,device=dev)[:4]; l=augment(x[ix],.02,.05,da); t=target[ix]
                b=u[perm[i*batch:(i+1)*batch]]; w=augment(b,.01,.025,ua); s=augment(b,.02,.05,ua)
                if hpl:
                    unc.train()
                    if i%5==0:
                        ox=torch.randperm(len(x),generator=outerr,device=dev)[:4]; o=augment(x[ox],.02,.05,oa)
                        g,h=meta_step(net,unc,oh,ou,l,t,w,s,o,target[ox]); sums[3]+=g; sums[4]+=h; meta+=1
                    with torch.no_grad(): pseudo=net(w)
                    pl,pr=net(torch.cat((l,s))).split((4,4)); sup=F.mse_loss(pl,t)
                    with torch.no_grad(): weight=.5*torch.exp(-unc(pr,pseudo))
                    unsup=(weight*(pr-pseudo).square()).mean(); loss=sup+10*unsup
                    step(loss,[oh,of]); stats.append((sup.detach(),unsup.detach(),weight.mean().detach()))
                else:
                    h=net.features(l); reg=F.l1_loss(net.read(h),t)
                    with torch.no_grad():
                        probs=rank_logits(net.arc(net.features(w).flatten(1))).softmax(-1); conf,idx=probs.max(-1); m=conf>=.95; pseudo=F.one_hot(idx,2).to(probs.dtype)
                    lam=rng.beta(.5,.5,size=2); lam=np.maximum(lam,1-lam)
                    sup=rank_loss(net.arc(h.flatten(1)),rank_targets(t),float(lam[0])); unsup=rank_loss(net.arc(net.features(s).flatten(1)),pseudo,float(lam[1]),m)
                    loss=reg+.2*sup+unsup; step(loss,[opt])
                    ema_parameters(net,teacher,.001,job.get('fast_ema',False))
                    stats.append((reg.detach(),sup.detach(),unsup.detach())); masks.append(m.sum()); total+=m.numel()
            for values in host_stats(stats): sums[:3]+=values
            if masks: selected=int(torch.stack(masks).sum().item())
            row=report(net if hpl else teacher,x,y,v,vy,False,epoch=ep,updates=ep*steps)
            if hpl: row.update(supervised=float(sums[0]/steps),unsupervised=float(sums[1]/steps),weight=float(sums[2]/steps),meta_updates=meta,indirect_grad=float(sums[3]/max(1,meta)),meta_grad=float(sums[4]/max(1,meta)))
            else: row.update(regression=float(sums[0]/steps),supervised_rank=float(sums[1]/steps),unsupervised_rank=float(sums[2]/steps),mask_ratio=selected/max(1,total),student_dl=stat(predict(net,x,False),y))
            history.append(row); checkpoint(run,cfg,models,opts,gs,rng,history,norm,dict(center=center,scale=scale)); print(row,flush=True)
    dump(run/'status.json',dict(complete=True,limit=limit,parameters=sum(p.numel() for p in net.parameters()),elapsed_s=time.perf_counter()-start,config=cfg))


def step(loss,opts):
    if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
    for opt in opts: opt.zero_grad(set_to_none=True)
    loss.backward()
    for opt in opts: opt.step()


def rank_loss(a,labels,lam,mask=None):
    diff=rank_logits(a); loss=soft_ce((1-lam)*diff,labels)+soft_ce(lam*diff,labels)
    return (loss if mask is None else loss*mask).mean()


def report(net,x,y,v,vy,classification,**row):
    row['dl']=stat(predict(net,x,classification),y)
    if len(v): row['val']=stat(predict(net,v,classification),vy)
    return row
