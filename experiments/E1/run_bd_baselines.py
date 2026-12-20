"""Fixed-budget BD baselines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime
from baseline_config import DEEP, PRE_EPOCHS, FINE_LR

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATA = REPO / 'data' / 'bd' / 'processed'


def run(method, seed, out, plots=False, device="cpu", fast_cuda=False):
    if method not in tuple(DEEP):
        raise ValueError(f"Unknown baseline: {method}")
    if fast_cuda and (device != "cuda" or method not in ("hpl", "rcus")):
        raise ValueError("Fast CUDA requires CUDA and HPL or SSR-RCUS.")
    if device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; check the PyTorch installation and GPU visibility.")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TANO_BD_DATA=str(DATA),
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TANO_PLOTS='1' if plots else '0', MPLBACKEND='Agg')
    if device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
    env['TANO_FAST_CUDA'] = '1' if fast_cuda else '0'
    sources = sorted((ROOT/'bd_baselines').glob('*.py')) + sorted((ROOT/'baselines').glob('*.py'))
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in sources + [REPO/'code/bd/dataset.py'])).hexdigest()
    common = dict(seed=seed, device=device, threads=1, fold=0, smoke=False,
                  data=str(DATA), source=digest, fast_ema=False, infer_batch=4, fast_cuda=fast_cuda)

    def call(folder, job, phases):
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'job.json').write_text(json.dumps(job, indent=2), encoding='utf-8')
        for phase in phases:
            subprocess.run([sys.executable, '-u', str(ROOT/'bd_baselines/worker.py'), phase, str(folder)],
                           cwd=REPO, env=env, check=True)

    if method == 'timesiam':
        pre = out/'pretrain'
        call(pre, dict(common, method='timesiam_pre', limit=PRE_EPOCHS), ('train',))
        final = out/'final'/f'n{DEEP[method]}'/f'lr{FINE_LR:g}'
        job = dict(common, method='timesiam_fine', limit=DEEP[method], lr=FINE_LR,
                   pretrained=str(pre/'checkpoint.pt'))
    else:
        final = out/'final'/f'n{DEEP[method]}'
        job = dict(common, method=method, limit=DEEP[method])
        if method == 'mt':
            job['horizon'] = DEEP[method]
    call(final, job, ('train', 'infer', 'evaluate'))
    (out/'final.json').write_text(json.dumps({'directory':final.relative_to(out).as_posix()}), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=tuple(DEEP), required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', type=Path)
    p.add_argument('--plots', action='store_true')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    p.add_argument('--fast-cuda', action='store_true', help='Enable nondeterministic cuDNN algorithms for HPL and SSR-RCUS.')
    a = p.parse_args()
    run(a.method, a.seed, a.out or REPO/'outputs/BD'/a.method/str(a.seed)/datetime.now().strftime('%Y%m%d%H%M%S%f'), a.plots, a.device, a.fast_cuda)
