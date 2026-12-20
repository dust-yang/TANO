import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dataio import OUTPUT, SEEDS, GROUPS, MODELS, RATIOS, HISTORY, write_csv


def collect(task,allow_partial):
    rows=[]; missing=[]
    for model in MODELS[task]:
        for group in GROUPS[task]:
            for seed in SEEDS:
                folder=OUTPUT/task/model/group/str(seed)
                runs=[]
                for status in folder.glob('*/status.json'):
                    p=status.parent; cfg=json.loads((p/'config.json').read_text())
                    if json.loads(status.read_text())['complete'] and not cfg['smoke']:
                        runs.append((p,cfg))
                if not runs:
                    missing.append((model,group,seed)); continue
                if len(runs)!=1: raise ValueError(f'Multiple formal runs: {folder}')
                p,cfg=runs[0]; met=json.loads((p/'metrics.json').read_text())
                rows.append(dict(process=cfg['process'],history=cfg['history'],train_data_sha256=cfg['train_data_sha256'],model=model,group=group,seed=seed,steps=cfg['steps'],batch=cfg['batch'],device=cfg['device'],n_estimators=cfg.get('n_estimators'),label_manifest_sha256=cfg['label_manifest_sha256'],**{f'{s}_{k}':v for s,m in met.items() for k,v in m.items()}))
    if missing and not allow_partial: raise ValueError(f'{task}: {len(missing)} missing runs: {missing[:5]}')
    if len({r['label_manifest_sha256'] for r in rows})>1: raise ValueError(f'{task}: inconsistent label libraries')
    if len({r['train_data_sha256'] for r in rows})>1 or any(r['process']!='bd' for r in rows): raise ValueError('Inconsistent BD data')
    if task=='response' and (len({r['history'] for r in rows})>1 or any(r['history']!=HISTORY for r in rows)): raise ValueError('Unexpected BD response history')
    for model in MODELS[task]:
        sub=[r for r in rows if r['model']==model]
        if len({(r['steps'],r['batch'],r['device'],r['n_estimators']) for r in sub})>1: raise ValueError(f'{task}: inconsistent configurations for {model}')
        if any((r['n_estimators']!=100 if model=='rf' else (r['steps'],r['batch'])!=(1200,32)) for r in sub): raise ValueError(f'{task}: nonstandard training budget for {model}')
    return rows


def aggregate(rows):
    out=[]
    for model,group in dict.fromkeys((r['model'],r['group']) for r in rows):
        sub=[r for r in rows if r['model']==model and r['group']==group]; d=dict(model=model,group=group,seeds=len(sub))
        for key in sub[0]:
            if key.startswith(('train_','test_')) and key != 'train_data_sha256' and not key.endswith('_n'):
                a=np.array([r[key] for r in sub],float); d[key+'_mean']=float(a.mean()); d[key+'_std']=float(a.std(ddof=1)) if len(a)>1 else None
        out.append(d)
    return out


def plots31(rows,out):
    fig,axs=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for i,model in enumerate(MODELS['supervision']):
        d={r['group']:r for r in rows if r['model']==model}
        for j,key in enumerate(('test_mae','test_acc')):
            ax=axs[j,i]
            for kind,label in [('human','Human-only'),('mixed','Human + TANO')]:
                pts=[(p,d.get('human_100' if p==100 else f'{kind}_{p}')) for p in RATIOS]
                pts=[(p,r) for p,r in pts if r is not None]
                if pts: ax.errorbar([p for p,r in pts],[r[key+'_mean'] for p,r in pts],yerr=[r[key+'_std'] or 0 for p,r in pts],marker='o',capsize=3,label=label)
            ax.set_title(model.upper()); ax.set_ylabel('MAE (steps)' if j==0 else 'Acc (%)'); ax.set_xlabel('Human labels (%)'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ('png','pdf'): fig.savefig(out/f'supervision.{ext}',dpi=300)
    plt.close(fig)


def plots32(rows,out):
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    models=[m for m in MODELS['response'] if any(r['model']==m for r in rows)]
    width=.8/len(models)
    names=dict(lstm='LSTM',tsmixer='TSMixer',dlinear='DLinear',patchtst='PatchTST',tide='TiDE',timemixer='TimeMixer')
    for ax,key in zip(axs,('test_mae','test_rmse')):
        for i,model in enumerate(models):
            d={r['group']:r for r in rows if r['model']==model}; groups=[g for g in GROUPS['response'] if g in d]
            if groups: ax.bar([GROUPS['response'].index(g)+width*(i-(len(models)-1)/2) for g in groups],[d[g][key+'_mean'] for g in groups],width,yerr=[d[g][key+'_std'] or 0 for g in groups],capsize=2,label=names[model])
        ax.set_xticks(range(3),['Raw','TANO','Ground Truth']); ax.set_ylabel(key.split('_')[1].upper()); ax.grid(axis='y',alpha=.2)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=len(models),frameon=False)
    fig.tight_layout(rect=(0,0,1,.9))
    for ext in ('png','pdf'): fig.savefig(out/f'response.{ext}',dpi=300)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--task',choices=['supervision','response','all'],default='all'); p.add_argument('--allow-partial',action='store_true'); p.add_argument('--plots',action='store_true'); a=p.parse_args()
    out=OUTPUT/'summary'; out.mkdir(parents=True,exist_ok=True)
    for task in (GROUPS if a.task=='all' else (a.task,)):
        rows=collect(task,a.allow_partial)
        if not rows: continue
        agg=aggregate(rows); write_csv(out/f'{task}_runs.csv',rows); write_csv(out/f'{task}_summary.csv',agg)
        if a.plots: (plots31 if task=='supervision' else plots32)(agg,out)
        print(f'{task}: {len(rows)} runs')
if __name__=='__main__': main()
