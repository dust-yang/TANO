"""Run TEP delay-labeling baselines."""
import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'experiments'/'E1'/'baselines'
DEEP=('tcn','mt','hpl','rcus','timesiam')
SEEDS=(1,11,101,1001,2026)
METRICS=('accuracy','mae','rmse','within1','delta_mae','continuous_mae')


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def csvwrite(path,rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def call(run,job,phase,env):
    run.mkdir(parents=True,exist_ok=True)
    write(run/'job.json',job)
    print(f'[{job["method"]}] {phase}: {run}',flush=True)
    subprocess.run([sys.executable,'-u',str(BASE/'worker.py'),phase,str(run)],check=True,env=env,cwd=ROOT)


def validated(method,seed,root,a,env,common):
    # Selection is restricted to labelled validation windows.
    unit='update' if method in ('tcn','mt') else 'epoch'
    if a.smoke: checks=[1]
    elif method=='tcn': checks=[400,800,1200]
    elif method=='mt': checks=[100,200,400,600] if a.mt_updates==600 else sorted(set([100,200,400,600,a.mt_updates]))
    elif method=='hpl': checks=[3,10,20,30]
    elif method=='rcus': checks=[n for n in (30,60,100,150,200,256) if n<=a.rcus_epochs]
    else: checks=[n for n in (25,50,100,150) if n<=a.fine_epochs]
    limit=checks[-1]; lrs=[.0001,.001] if method=='timesiam' else [None]
    if a.smoke and method=='timesiam': lrs=[.001]
    job=dict(common,method=method,seed=seed,fold=0,limit=limit)
    if method=='mt': job['horizon']=a.mt_updates if not a.smoke else 600
    if method=='timesiam':
        pre=root/'pretrain'; pre_job=dict(common,method='timesiam_pre',seed=seed,fold=0,limit=1 if a.smoke else a.pre_epochs)
        call(pre,pre_job,'train',env); job.update(method='timesiam_fine',pretrained=str(pre/'checkpoint.pt'))
    rows=[]
    for lr in lrs:
        histories=[]; j=dict(job)
        if lr is not None: j['lr']=lr
        cv=root/'validation'/(f'lr{lr:g}' if lr is not None else 'default')
        for fold in range(1,6):
            run=cv/f'fold{fold}'; call(run,dict(j,fold=fold),'train',env)
            hist=read(run/'training.json'); histories.append({r[unit]:r['val'] for r in hist})
        for n in checks:
            vals=[h[n] for h in histories]
            rows.append(dict(limit=n,lr=lr,**{k:sum(v[k] for v in vals)/5 for k in ('accuracy','mae','continuous_mae','continuous_mse','within1')}))
    key='continuous_mse' if method=='hpl' else 'continuous_mae' if method=='rcus' else 'mae'
    best=min(rows,key=lambda r:(r[key],r['limit'],r['lr'] or 0))
    final=dict(job,limit=best['limit']);
    if best['lr'] is not None: final['lr']=best['lr']
    csvwrite(root/'cv_summary.csv',rows); write(root/'selection.json',dict(metric=key,selected=best,job=final)); print('Selected:',best,flush=True)


def run_method(method,seed,root,a,env,common):
    root.mkdir(parents=True,exist_ok=True)
    if a.phase=='train':
        limits={'tcn':a.tcn_updates,'mt':a.mt_updates,'hpl':a.hpl_epochs,'rcus':a.rcus_epochs,'timesiam':a.fine_epochs}
        job=dict(common,method=method,seed=seed,fold=0,limit=1 if a.smoke else limits[method])
        if method=='mt': job['horizon']=a.mt_updates
        if method=='timesiam':
            pre=root/'pretrain'
            call(pre,dict(common,method='timesiam_pre',seed=seed,fold=0,limit=1 if a.smoke else a.pre_epochs),'train',env)
            job.update(method='timesiam_fine',pretrained=str(pre/'checkpoint.pt'),lr=a.fine_lr)
        final=root/'final'/f'n{job["limit"]}'
        if 'lr' in job: final=final/f'lr{job["lr"]:g}'
        for phase in ('train','infer','evaluate'): call(final,job,phase,env)
        write(root/'final.json',{'directory':str(final.relative_to(root))})
        return
    if a.phase!='final': validated(method,seed,root,a,env,common)
    if a.phase!='validate':
        selection=read(root/'selection.json'); job=selection['job']
        if job['device']!=common['device'] or job['smoke']!=common['smoke'] or job['data']!=common['data'] or job['source']!=common['source'] or job.get('fast_cuda',False)!=common['fast_cuda']: raise ValueError('Validation configuration does not match')
        final=root/'final'/f'n{job["limit"]}'
        if 'lr' in job: final=final/f'lr{job["lr"]:g}'
        for phase in ('train','infer','evaluate'): call(final,job,phase,env)
        write(root/'final.json',{'directory':str(final.relative_to(root))})


def final_folder(run):
    pointer=run/'final.json'
    if not pointer.is_file(): return None
    folder=run/read(pointer)['directory']
    required=('job.json','metrics.json','evaluated_predictions.csv','predictions.csv','status.json')
    if all((folder/f).is_file() for f in required) and read(folder/'status.json')['complete']:
        if (folder/'checkpoint.pt').is_file() or (folder/'checkpoint.json').is_file():
            return folder
    return None


def mean_std(rows, suffix=''):
    out={}
    for k in METRICS:
        vals=[r[k+suffix] for r in rows]
        out[k+'_mean']=statistics.mean(vals)
        out[k+'_std']=statistics.stdev(vals) if len(vals)>1 else ''
    return out


def summarize(root, plan):
    rows=[]
    for method in plan['methods']:
        for seed in plan['seeds']:
            for repeat in range(1, plan['repeats']+1):
                run=root/method/f'seed{seed}'/f'repeat{repeat:02d}'
                folder=final_folder(run)
                if folder is None: continue
                for group,v in read(folder/'metrics.json').items():
                    rows.append(dict(method=method,seed=seed,repeat=repeat,group=group,**v))
    csvwrite(root/'summary.csv',rows)
    seeds=[]; aggregate=[]; pooled=[]
    for method,group in sorted({(r['method'],r['group']) for r in rows}):
        rr=[r for r in rows if r['method']==method and r['group']==group]
        nrep=plan['repeats']
        nseed=len(plan['seeds'])
        ss=[]
        for seed in sorted({r['seed'] for r in rr}):
            sr=[r for r in rr if r['seed']==seed]
            row=dict(method=method,group=group,seed=seed,runs=len(sr),expected_runs=nrep,complete=len(sr)==nrep,**mean_std(sr))
            seeds.append(row)
            if row['complete']: ss.append(row)
        if ss:
            aggregate.append(dict(method=method,group=group,seeds=len(ss),expected_seeds=nseed,
                                  runs=sum(r['runs'] for r in ss),complete=len(ss)==nseed,**mean_std(ss,'_mean')))
        pooled.append(dict(method=method,group=group,seeds=len({r['seed'] for r in rr}),
                           runs=len(rr),expected_runs=nseed*nrep,complete=len(rr)==nseed*nrep,**mean_std(rr)))
    csvwrite(root/'seed_summary.csv',seeds)
    csvwrite(root/'aggregate.csv',aggregate)
    csvwrite(root/'run_aggregate.csv',pooled)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=(*DEEP,'all'),default='all')
    p.add_argument('--seeds',type=int,nargs='+',default=None)
    p.add_argument('--repeats',type=int,default=1,help='Independent runs per seed (same seed, new model)')
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--phase',choices=['train','all','validate','final'],default='train')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data'/'tep'/'ARX'); p.add_argument('--results-dir',type=Path,default=ROOT/'outputs'/'baselines')
    p.add_argument('--run-dir',type=Path,help='Resume a timestamped baseline run')
    p.add_argument('--threads',type=int,default=1)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--fast-cuda',dest='fast_cuda',action='store_true',help='Allow non-deterministic CUDA algorithms (default for external CUDA baselines)')
    mode.add_argument('--deterministic',dest='fast_cuda',action='store_false',help='Require deterministic CUDA algorithms')
    p.set_defaults(fast_cuda=None)
    p.add_argument('--fast-ema',action='store_true',help='Optional batched EMA; verify on your GPU first')
    p.add_argument('--infer-batch',type=int,default=4,help='Inference batch only; training/validation unchanged')
    p.add_argument('--tcn-updates',type=int,default=1200)
    p.add_argument('--hpl-epochs',type=int,default=10)
    p.add_argument('--fine-lr',type=float,default=.001)
    p.add_argument('--mt-updates',type=int,choices=[600,1200,1800],default=600)
    p.add_argument('--rcus-epochs',type=int,choices=[100,150,200,256],default=100)
    p.add_argument('--pre-epochs',type=int,default=100); p.add_argument('--fine-epochs',type=int,choices=[50,100,150],default=50)
    p.add_argument('--smoke',action='store_true',help='Short CPU integration test; not for reporting')
    a=p.parse_args(); data=a.data_dir.resolve(); results=a.results_dir.resolve()
    if a.seeds is None: a.seeds=list(SEEDS)
    if a.fast_cuda is None: a.fast_cuda=a.device=='cuda'
    if a.repeats<1 or len(set(a.seeds))!=len(a.seeds): p.error('Use positive repeats and distinct seeds')
    if min(a.threads,a.pre_epochs,a.tcn_updates,a.hpl_epochs,a.infer_batch)<1 or not 0<a.fine_lr or any(s<0 for s in a.seeds): p.error('Invalid training configuration')
    if not (data/'dataset_manifest.json').is_file(): p.error('TEP data directory not found')
    if not (data/'evaluation'/'window_labels'/'UL_test').is_dir(): p.error('Install the evaluation data before running the baselines')
    if a.fast_cuda and (a.device!='cuda'): p.error('--fast-cuda is for external CUDA learning baselines')
    if a.device=='cuda':
        import torch
        if not torch.cuda.is_available(): p.error('CUDA unavailable; install CUDA-enabled PyTorch or use --device cpu')
    env=dict(os.environ,TEP_DATA=str(data),CUBLAS_WORKSPACE_CONFIG=':4096:8',TANO_FAST_CUDA='1' if a.fast_cuda else '0')
    if a.phase=='final' and not a.run_dir: p.error('--phase final requires --run-dir')
    root=a.run_dir.resolve() if a.run_dir else results/datetime.now().strftime('%Y%m%d%H%M%S_%f')
    root.mkdir(parents=True,exist_ok=True); print('Results:',root,flush=True)
    source=hashlib.sha256(b''.join(f.read_bytes() for f in sorted(BASE.glob('*.py')))+ (ROOT/'code'/'tep'/'dataset.py').read_bytes()).hexdigest()
    common=dict(device=a.device,threads=a.threads,smoke=a.smoke,data=str(data),source=source,fast_ema=a.fast_ema,infer_batch=a.infer_batch,fast_cuda=a.fast_cuda)
    methods=list(DEEP if a.method=='all' else (a.method,))
    plan=dict(methods=methods,seeds=a.seeds,repeats=a.repeats,selection=a.phase!='train',
              **{k:getattr(a,k) for k in ('tcn_updates','mt_updates','hpl_epochs','rcus_epochs','pre_epochs','fine_epochs','fine_lr')})
    config=dict(common=common,plan=plan)
    if (root/'run.json').exists():
        old=read(root/'run.json')
        if any(old.get(k)!=v for k,v in config.items()): p.error('Run directory configuration differs; use a new directory')
    else:
        if any(root.iterdir()): p.error('Use an empty directory for a new experiment')
        write(root/'run.json',dict(config,created=datetime.now().isoformat()))
    for method in methods:
        for seed in a.seeds:
            for repeat in range(1,a.repeats+1):
                run=root/method/f'seed{seed}'/f'repeat{repeat:02d}'
                if a.phase!='validate' and final_folder(run) is not None:
                    print('Completed:',run,flush=True)
                else:
                    run_method(method,seed,run,a,env,common)
                summarize(root,plan)


if __name__=='__main__': main()
