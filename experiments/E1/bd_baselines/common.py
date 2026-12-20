import csv
import json
import os
from pathlib import Path
import numpy as np
from data import ds, pack, normalize


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csvwrite(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def setup(seed, device, threads):
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    fast_cuda = device == 'cuda' and os.environ.get('TANO_FAST_CUDA') == '1'
    deterministic = not fast_cuda
    torch.use_deterministic_algorithms(deterministic, warn_only=(device == 'cuda'))
    torch.backends.cudnn.benchmark = fast_cuda
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device(device)


def dl_data(fold, device, norm=None):
    import torch
    x, keys = pack(ds.visible_records('dl_train'))
    labels = {r['id']: r['tau_steps'] for r in ds.reference_labels()}
    y = np.array([labels[rid] for rid, _, _ in keys])
    val = np.zeros(len(keys), dtype=bool) if fold == 0 else np.array([m == fold for _, _, m in keys])
    tr = ~val
    if norm is None:
        norm = [[float(a.mean()), float(a.std())] for a in (x[tr, 0], x[tr, 1, ds.MAX_LAG:])]
    x = torch.tensor(normalize(x, norm), device=device)
    train = torch.tensor(np.flatnonzero(tr), device=device)
    valid = torch.tensor(np.flatnonzero(val), device=device)
    return x[train], y[tr], x[valid], y[val], norm


def ul_data(norm, device):
    import torch
    return torch.tensor(normalize(pack(ds.visible_records('ul_train_seen'))[0], norm), device=device)


def stat(p, y):
    e = np.clip(np.floor(p+.5), 0, ds.MAX_LAG)-y
    return dict(accuracy=float((e == 0).mean()), mae=float(abs(e).mean()),
                continuous_mae=float(abs(p-y).mean()), continuous_mse=float(((p-y)**2).mean()),
                within1=float((abs(e)<=1).mean()))


def metrics(rows):
    p = np.array([r['tau_steps'] for r in rows]); y = np.array([r['truth'] for r in rows])
    e = p-y; raw = np.array([r['raw_tau'] for r in rows]).clip(0, ds.MAX_LAG)
    d = [abs((b['tau_steps']-a['tau_steps'])-(b['truth']-a['truth']))
         for a,b in zip(rows,rows[1:]) if a['record_id']==b['record_id'] and b['window_idx']==a['window_idx']+1]
    return dict(n=len(rows), accuracy=float((e==0).mean()), mae=float(abs(e).mean()),
                rmse=float(np.sqrt((e**2).mean())), within1=float((abs(e)<=1).mean()),
                delta_mae=float(np.mean(d)) if d else None, continuous_mae=float(abs(raw-y).mean()), edges=len(d))


def save(path, obj):
    import torch
    tmp = path.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,path)


def load(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True)


def checkpoint(run, config, models, opts, generators, rng, history, norm, extra=None):
    import torch
    obj = dict(config=config, models={k:v.state_dict() for k,v in models.items()},
               optimizers=[o.state_dict() for o in opts], generators=[g.get_state() for g in generators],
               rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if config['device']=='cuda' else [],
               np_rng=rng.bit_generator.state, history=history, norm=norm, extra=extra or {})
    save(run/'checkpoint.pt',obj)
    dump(run/'training.json',history)


def restore(run, config, models, opts, generators, rng, norm):
    import torch
    p=run/'checkpoint.pt'
    if not p.exists(): return [], {}
    ck=load(p)
    if ck['config']!=config or ck['norm']!=norm: raise ValueError(f'Configuration changed: {run}')
    for k,v in models.items(): v.load_state_dict(ck['models'][k])
    for o,s in zip(opts,ck['optimizers']): o.load_state_dict(s)
    for g,s in zip(generators,ck['generators']): g.set_state(s)
    torch.set_rng_state(ck['rng'])
    if config['device']=='cuda': torch.cuda.set_rng_state_all(ck['cuda_rng'])
    rng.bit_generator.state=ck['np_rng']
    return ck['history'],ck['extra']
