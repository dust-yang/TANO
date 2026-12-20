import argparse, hashlib, os, random, time, sys, json
from pathlib import Path
from datetime import datetime
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from torch.nn import functional as F
from dataio import ROOT, LABELS, OUTPUT, SEEDS, GROUPS, MODELS, HISTORY, N_CANDIDATES, records, keys, truth, teacher, norm_stats, features, select_labels, responses, dump, write_csv
sys.path.insert(0,str(ROOT/'experiments'/'E3'/'code'))
from models import make
from torch import nn

class RelationMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Flatten(),nn.Linear(4*N_CANDIDATES,64),nn.GELU(),nn.Linear(64,N_CANDIDATES))
    def forward(self,x): return self.net(x)
from sklearn.ensemble import RandomForestRegressor

def fit(net_fn,x,y,seed,steps,batch,dev,classification):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    net=net_fn().to(dev); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(seed+9000); x=torch.as_tensor(x,device=dev); y=torch.as_tensor(y,device=dev)
    net.train()
    for i in range(steps):
        idx=torch.as_tensor(rng.integers(len(x),size=batch),device=dev)
        p=net(x[idx]); target=y[idx]
        loss=F.cross_entropy(p,target) if classification else F.smooth_l1_loss(p,target,beta=1.)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),5.); opt.step()
    return net

@torch.no_grad()
def predict(net,x,dev,batch=512):
    net.eval(); return torch.cat([net(v) for v in torch.as_tensor(x,device=dev).split(batch)]).cpu().numpy()

def metrics(p,y):
    p,y=p.ravel(),y.ravel(); e=p-y; den=((y-y.mean())**2).sum()
    return dict(n=len(y),mae=float(np.abs(e).mean()),rmse=float(np.sqrt((e**2).mean())),r2=float(1-(e**2).sum()/den) if den else None)

def relation_metrics(logits,y):
    z=logits-logits.max(1,keepdims=True); p=np.exp(z); p/=p.sum(1,keepdims=True)
    raw=p@np.arange(N_CANDIDATES); top=logits.argmax(1); discrete=np.floor(raw+.5).astype(int)
    out=metrics(raw,y); out.update(acc=float(100*np.mean(discrete==y)),hit1=float(100*np.mean(top==y)),mrr=float(np.mean(1/(1+(logits>logits[np.arange(len(y)),y,None]).sum(1)))),top1_mae=float(np.abs(top-y).mean()))
    return out,raw,top

def run(task,name,group,tr,te,auto,norm,a,dev,stamp):
    base=(OUTPUT.with_name(OUTPUT.name+'_smoke') if a.smoke else OUTPUT)/task/name/group/str(a.seed)
    start=time.time()
    config=dict(process='bd',task=task,model=name,group=group,seed=a.seed,annotation_seed=1,manual_subset_seed=1,steps=a.steps,batch=a.batch,device=str(dev),smoke=a.smoke,protocol='fixed_labels_reuse',label_manifest_sha256=a.manifest_sha,history=a.history if task=='response' else None)
    if name=='rf':
        config.update(device='cpu',steps=None,batch=None,n_estimators=2 if a.smoke else 100,random_state=a.seed,n_jobs=a.jobs)
    config.update(eval_batch=a.eval_batch,threads=a.threads,train_data_sha256=a.data_sha)
    if not a.smoke:
        for status in base.glob('*/status.json'):
            if json.loads(status.read_text()).get('complete'):
                old=json.loads((status.parent/'config.json').read_text())
                # The extra per-run counts and target description are derived below.
                if any(old.get(k)!=v for k,v in config.items()):
                    raise ValueError(f'Existing run has a different configuration: {status.parent}')
                print('Skip completed:',status.parent,flush=True)
                return
    out=base/stamp; out.mkdir(parents=True,exist_ok=False)
    if task=='supervision':
        ids=keys(tr); chosen,y,manual=select_labels(ids,truth(tr,'UL_train'),auto,1,group)
        x,xt=a.features
        x=x[chosen]; it=keys(te); fn=RelationMLP
        config.update(human_count=int(manual.sum()),auto_count=int(len(manual)-manual.sum()),human_ratio=int(group.split('_')[1]))
    else:
        label_train=truth(tr,'UL_train') if group=='GT' else auto if group=='TANO' else None
        x,y,ids=responses(tr,norm,label_train,a.history); fn=lambda:make(name,1,1,a.history)
        config.update(target='response at aligned time',input='input history only',stride=1)
    if a.smoke:
        x,y=x[:min(len(x),128)],y[:min(len(y),128)]
        if task=='supervision': xt,it=xt[:128],it[:128]
    dump(out/'config.json',config)
    if name=='rf':
        rf=RandomForestRegressor(n_estimators=config['n_estimators'],random_state=a.seed,n_jobs=a.jobs)
        x,xt=x.reshape(-1,4*N_CANDIDATES),xt.reshape(-1,4*N_CANDIDATES)
        rf.fit(x,y)
        train_pred=rf.predict(x); raw=rf.predict(xt)
        actual=truth(te,'UL_test'); yt=np.array([actual[k] for k in it])
        train_metrics=metrics(train_pred,y); test_metrics=metrics(raw,yt)
        train_metrics['acc']=float(100*np.mean(np.floor(train_pred+.5)==y))
        test_metrics['acc']=float(100*np.mean(np.floor(raw+.5)==yt))
        write_csv(out/'predictions.csv',[dict(record_id=r,window_idx=k,truth=int(t),raw_tau=float(v)) for (r,k),t,v in zip(it,yt,raw)])
        dump(out/'metrics.json',dict(train=train_metrics,test=test_metrics)); dump(out/'status.json',dict(complete=True,seconds=time.time()-start)); print(task,name,group,test_metrics,flush=True)
        return
    net=fit(fn,x,y,a.seed,a.steps,a.batch,dev,task=='supervision')

    if task=='supervision':
        train_metrics,_,_=relation_metrics(predict(net,x,dev,a.eval_batch),y)
        logits=predict(net,xt,dev,a.eval_batch); actual=truth(te,'UL_test'); yt=np.array([actual[k] for k in it])
        test_metrics,raw,top=relation_metrics(logits,yt)
        write_csv(out/'predictions.csv',[dict(record_id=r,window_idx=k,truth=int(t),raw_tau=float(p),top1=int(v)) for (r,k),t,p,v in zip(it,yt,raw,top)])
    else:
        label_test=truth(te,'UL_test') if group=='GT' else auto if group=='TANO' else None
        xt,yt,it=responses(te,norm,label_test,a.history); mu,sd=norm[1]
        if a.smoke: xt,yt,it=xt[:256],yt[:256],it[:256]
        p=predict(net,xt,dev,a.eval_batch)*sd+mu; yt=yt*sd+mu
        train_metrics=metrics(predict(net,x,dev,a.eval_batch)*sd+mu,y*sd+mu); test_metrics=metrics(p,yt)
        np.savez_compressed(out/'predictions.npz',record_id=np.array([r for r,k in it]),time_index=np.array([k for r,k in it]),prediction=p.ravel(),truth=yt.ravel())
    dump(out/'metrics.json',dict(train=train_metrics,test=test_metrics)); dump(out/'status.json',dict(complete=True,seconds=time.time()-start)); print(task,name,group,test_metrics,flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=['supervision','response','all'],default='all'); p.add_argument('--seed',type=int,choices=SEEDS,default=1); p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS); p.add_argument('--model',default='all'); p.add_argument('--models',nargs='+'); p.add_argument('--group',default='all'); p.add_argument('--steps',type=int,default=1200); p.add_argument('--batch',type=int,default=32); p.add_argument('--threads',type=int,default=2); p.add_argument('--jobs',type=int,default=4); p.add_argument('--device',choices=['cpu','cuda'],default='cuda'); p.add_argument('--smoke',action='store_true'); p.add_argument('--labels',type=Path,default=LABELS); p.add_argument('--history',type=int,default=HISTORY); p.add_argument('--eval-batch',type=int,default=512); a=p.parse_args()
    if min(a.steps,a.batch,a.threads,a.jobs,a.eval_batch)<1: p.error('Positive steps, batch, threads and jobs required')
    if not a.smoke and (a.steps,a.batch,a.history)!=(1200,32,HISTORY): p.error('Formal BD E3 uses 1200 updates, batch 32, history 120')
    if a.history<5 or a.history%5 or a.history>240: p.error('History must be divisible by 5, between 5 and 240')
    if a.models is not None and a.model!='all': p.error('Use --model or --models, not both')
    seeds=a.seeds if a.seeds is not None else [a.seed]
    if len(set(seeds))!=len(seeds) or (a.models is not None and len(set(a.models))!=len(a.models)): p.error('Duplicate seeds or models')
    if a.smoke: a.steps=2
    tasks=tuple(GROUPS) if a.task=='all' else (a.task,)
    plan=[]
    for task in tasks:
        names=a.models if a.models is not None else MODELS[task] if a.model=='all' else (a.model,); groups=GROUPS[task] if a.group=='all' else (a.group,)
        if not set(names)<=set(MODELS[task]) or not set(groups)<=set(GROUPS[task]): p.error(f'Invalid model/group for {task}')
        plan.extend((task,name,group) for name in names for group in groups)
    if a.device=='cuda' and not torch.cuda.is_available() and any(name!='rf' for _,name,_ in plan): p.error('CUDA unavailable; use --device cpu')
    dev=torch.device(a.device); torch.set_num_threads(a.threads); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.use_deterministic_algorithms(True); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    tr,te=records(); norm=norm_stats(tr); a.manifest_sha=hashlib.sha256((a.labels/'manifest.json').read_bytes()).hexdigest()
    digest=hashlib.sha256()
    for r in tr+te:
        digest.update(r.rid.encode()); digest.update(r.x.tobytes()); digest.update(r.y.tobytes())
    a.data_sha=digest.hexdigest()
    if 'supervision' in tasks: a.features=(features(tr,norm),features(te,norm))
    for seed in seeds:
        a.seed=seed; auto=teacher(1,tr,te,a.labels); stamp=datetime.now().strftime('%Y%m%d%H%M%S_%f')
        for task,name,group in plan:
            run(task,name,group,tr,te,auto,norm,a,dev,stamp)
if __name__=='__main__': main()
